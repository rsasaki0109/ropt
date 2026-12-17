//! Browser playground for ropt, compiled to `wasm32-unknown-unknown`.
//!
//! The ABI is deliberately raw (`extern "C"` + linear memory) so the page needs no
//! bindgen toolchain: JavaScript copies UTF-8 input into a buffer from [`ropt_alloc`],
//! calls an exported function and reads results through pointer/length getters.
//! Every solver step is a genuine `ropt::solve_local` / `ropt::solve` LM trial.
use ropt::{
    DVector, LinearSolver, Loss, Options, Termination,
    autodiff::{AutoDiff, Jet},
    g2o::{LoadedPoseGraph2, PoseGraph2, PoseJacobian},
    sparse::CgOptions,
    *,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Plain SE2 helpers (x, y, theta) used for data preparation only.
// ---------------------------------------------------------------------------
type Pose = [f64; 3];
fn wrap(a: f64) -> f64 {
    let mut a = (a + PI) % (2.0 * PI);
    if a < 0.0 {
        a += 2.0 * PI;
    }
    a - PI
}
fn compose(a: Pose, b: Pose) -> Pose {
    let (s, c) = a[2].sin_cos();
    [
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        wrap(a[2] + b[2]),
    ]
}
fn inverse(a: Pose) -> Pose {
    let (s, c) = a[2].sin_cos();
    [-(c * a[0] + s * a[1]), s * a[0] - c * a[1], wrap(-a[2])]
}
fn between(a: Pose, b: Pose) -> Pose {
    compose(inverse(a), b)
}

/// Small deterministic PRNG (xorshift64*) with Box–Muller normals.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

// ---------------------------------------------------------------------------
// Raw graph: what the page edits (seeds, noise) before handing text to ropt.
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct RawEdge {
    pub from: u64,
    pub to: u64,
    pub measurement: Pose,
    /// Upper triangle: I11 I12 I13 I22 I23 I33.
    pub information: [f64; 6],
}
#[derive(Clone, Debug, Default)]
pub struct RawGraph {
    pub vertices: BTreeMap<u64, Pose>,
    pub edges: Vec<RawEdge>,
    pub fixed: BTreeSet<u64>,
    /// Ground truth, only for generated worlds.
    pub truth: Option<BTreeMap<u64, Pose>>,
}

fn parse_numbers<const K: usize>(fields: &[&str], line: usize) -> Result<[f64; K], String> {
    if fields.len() < K {
        return Err(format!("line {line}: expected {K} numbers"));
    }
    let mut out = [0.0; K];
    for (o, f) in out.iter_mut().zip(fields) {
        *o = f
            .parse()
            .map_err(|_| format!("line {line}: bad number '{f}'"))?;
    }
    Ok(out)
}
fn parse_id(s: Option<&&str>, line: usize) -> Result<u64, String> {
    s.ok_or(format!("line {line}: missing id"))?
        .parse()
        .map_err(|_| format!("line {line}: bad id"))
}

impl RawGraph {
    /// Lenient 2D g2o reader. Vertices missing from the file are seeded by
    /// composing measurements outward from known (or first) vertices.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut g = RawGraph::default();
        for (i, raw) in text.lines().enumerate() {
            let line = i + 1;
            let l = raw.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = l.split_whitespace().collect();
            match f[0] {
                "VERTEX_SE2" | "VERTEX2" => {
                    let id = parse_id(f.get(1), line)?;
                    g.vertices.insert(id, parse_numbers::<3>(&f[2..], line)?);
                }
                "EDGE_SE2" | "EDGE2" => {
                    let from = parse_id(f.get(1), line)?;
                    let to = parse_id(f.get(2), line)?;
                    let m = parse_numbers::<3>(f.get(3..).unwrap_or(&[]), line)?;
                    let mut info = parse_numbers::<6>(f.get(6..).unwrap_or(&[]), line)?;
                    if f[0] == "EDGE2" {
                        // Legacy TORO-like order: I11 I12 I22 I33 I13 I23.
                        info = [info[0], info[1], info[4], info[2], info[5], info[3]];
                    }
                    g.edges.push(RawEdge {
                        from,
                        to,
                        measurement: m,
                        information: info,
                    });
                }
                "FIX" => {
                    for id in &f[1..] {
                        g.fixed.insert(parse_id(Some(id), line)?);
                    }
                }
                other => return Err(format!("line {line}: unsupported record '{other}'")),
            }
        }
        if g.edges.is_empty() {
            return Err("no EDGE_SE2 records found".into());
        }
        g.fill_missing_vertices();
        Ok(g)
    }

    fn fill_missing_vertices(&mut self) {
        let mut ids: BTreeSet<u64> = self.vertices.keys().copied().collect();
        for e in &self.edges {
            ids.insert(e.from);
            ids.insert(e.to);
        }
        if ids.len() == self.vertices.len() {
            return;
        }
        let seeds: BTreeMap<u64, Pose> = self.vertices.clone();
        let filled = self.dead_reckon(&seeds, &mut Rng::new(1), 0.0, 0.0);
        for id in ids {
            self.vertices
                .entry(id)
                .or_insert_with(|| filled.get(&id).copied().unwrap_or([0.0; 3]));
        }
    }

    /// Breadth-first composition of (optionally noisy) measurements, preferring
    /// sequential odometry edges so the result looks like dead reckoning.
    fn dead_reckon(
        &self,
        seeds: &BTreeMap<u64, Pose>,
        rng: &mut Rng,
        sigma_t: f64,
        sigma_r: f64,
    ) -> BTreeMap<u64, Pose> {
        let mut adjacency: BTreeMap<u64, Vec<(u64, Pose, bool)>> = BTreeMap::new();
        let mut ordered: Vec<&RawEdge> = self.edges.iter().collect();
        ordered.sort_by_key(|e| (e.from.abs_diff(e.to) != 1, e.from.min(e.to)));
        for e in ordered {
            let noisy = [
                e.measurement[0] + sigma_t * rng.normal(),
                e.measurement[1] + sigma_t * rng.normal(),
                e.measurement[2] + sigma_r * rng.normal(),
            ];
            let odometry = e.from.abs_diff(e.to) == 1;
            adjacency
                .entry(e.from)
                .or_default()
                .push((e.to, noisy, odometry));
            adjacency
                .entry(e.to)
                .or_default()
                .push((e.from, inverse(noisy), odometry));
        }
        let mut out: BTreeMap<u64, Pose> = BTreeMap::new();
        let roots: Vec<u64> = adjacency.keys().copied().collect();
        for root in roots {
            if out.contains_key(&root) {
                continue;
            }
            out.insert(root, seeds.get(&root).copied().unwrap_or([0.0; 3]));
            // Odometry edges first; a closure edge is used only when odometry
            // cannot reach anything new (e.g. a graph split into sessions).
            let mut queue = VecDeque::from([root]);
            let mut frontier: Vec<u64> = Vec::new();
            loop {
                while let Some(v) = queue.pop_front() {
                    let base = out[&v];
                    for &(w, m, odometry) in &adjacency[&v] {
                        if out.contains_key(&w) {
                            continue;
                        }
                        if odometry {
                            out.insert(w, compose(base, m));
                            queue.push_back(w);
                        } else {
                            frontier.push(v);
                        }
                    }
                }
                let mut next = None;
                while let Some(&v) = frontier.last() {
                    match adjacency[&v].iter().find(|(w, _, _)| !out.contains_key(w)) {
                        Some(&(w, m, _)) => {
                            next = Some((w, compose(out[&v], m)));
                            break;
                        }
                        None => {
                            frontier.pop();
                        }
                    }
                }
                let Some((w, p)) = next else { break };
                out.insert(w, p);
                queue.push_back(w);
            }
        }
        out
    }

    /// Replace seeds with dead reckoning through noisy measurements (gauge fixed at
    /// the first vertex's current seed).
    pub fn reseed_dead_reckoning(&mut self, seed: u64, sigma_t: f64, sigma_r: f64) {
        let first = self.vertices.iter().next().map(|(&k, &v)| (k, v));
        let seeds: BTreeMap<u64, Pose> = first.into_iter().collect();
        let filled = self.dead_reckon(&seeds, &mut Rng::new(seed), sigma_t, sigma_r);
        for (k, v) in self.vertices.iter_mut() {
            if let Some(p) = filled.get(k) {
                *v = *p;
            }
        }
    }

    /// Gaussian jitter on every non-fixed seed (the smallest id stays as anchor).
    pub fn jitter(&mut self, seed: u64, sigma_t: f64, sigma_r: f64) {
        let mut rng = Rng::new(seed);
        let first = self.vertices.keys().next().copied();
        for (k, v) in self.vertices.iter_mut() {
            if Some(*k) == first || self.fixed.contains(k) {
                continue;
            }
            v[0] += sigma_t * rng.normal();
            v[1] += sigma_t * rng.normal();
            v[2] = wrap(v[2] + sigma_r * rng.normal());
        }
    }

    pub fn to_g2o(&self) -> String {
        let mut s = String::with_capacity(64 * (self.vertices.len() + self.edges.len()));
        for (id, p) in &self.vertices {
            let _ = writeln!(s, "VERTEX_SE2 {id} {:e} {:e} {:e}", p[0], p[1], p[2]);
        }
        for e in &self.edges {
            let (m, w) = (e.measurement, e.information);
            let _ = writeln!(
                s,
                "EDGE_SE2 {} {} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e}",
                e.from, e.to, m[0], m[1], m[2], w[0], w[1], w[2], w[3], w[4], w[5]
            );
        }
        for id in &self.fixed {
            let _ = writeln!(s, "FIX {id}");
        }
        s
    }

    /// Random Manhattan-world walk with noisy odometry and place-recognition closures.
    pub fn generate(
        poses: usize,
        sigma_t: f64,
        sigma_r: f64,
        closure_probability: f64,
        seed: u64,
    ) -> Self {
        let poses = poses.clamp(10, 5000);
        let mut rng = Rng::new(seed);
        let half = ((poses as f64).sqrt() * 0.9).max(3.0).round();
        let mut truth = vec![[0.0, 0.0, 0.0]];
        let mut cell = (0i64, 0i64);
        let mut heading = 0i64; // multiples of 90 degrees
        for _ in 1..poses {
            let r = rng.uniform();
            if r < 0.15 {
                heading += 1;
            } else if r < 0.30 {
                heading -= 1;
            }
            for _ in 0..4 {
                let (dx, dy) = [(1, 0), (0, 1), (-1, 0), (0, -1)][heading.rem_euclid(4) as usize];
                let next = (cell.0 + dx, cell.1 + dy);
                if (next.0 as f64).abs() <= half && (next.1 as f64).abs() <= half {
                    break;
                }
                heading += if rng.uniform() < 0.5 { 1 } else { -1 };
            }
            let (dx, dy) = [(1, 0), (0, 1), (-1, 0), (0, -1)][heading.rem_euclid(4) as usize];
            cell = (cell.0 + dx, cell.1 + dy);
            truth.push([
                cell.0 as f64,
                cell.1 as f64,
                wrap(heading as f64 * PI / 2.0),
            ]);
        }
        let info_odo = [
            1.0 / (sigma_t * sigma_t),
            0.0,
            0.0,
            1.0 / (sigma_t * sigma_t),
            0.0,
            1.0 / (sigma_r * sigma_r),
        ];
        let (lt, lr) = (sigma_t * 0.5, sigma_r * 0.5);
        let info_loop = [
            1.0 / (lt * lt),
            0.0,
            0.0,
            1.0 / (lt * lt),
            0.0,
            1.0 / (lr * lr),
        ];
        let mut g = RawGraph::default();
        let noisy = |rng: &mut Rng, m: Pose, st: f64, sr: f64| {
            [
                m[0] + st * rng.normal(),
                m[1] + st * rng.normal(),
                wrap(m[2] + sr * rng.normal()),
            ]
        };
        let mut seed_pose = [0.0, 0.0, 0.0];
        g.vertices.insert(0, seed_pose);
        let mut visited: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        visited.entry((0, 0)).or_default().push(0);
        for i in 1..truth.len() {
            let m = noisy(&mut rng, between(truth[i - 1], truth[i]), sigma_t, sigma_r);
            seed_pose = compose(seed_pose, m);
            g.vertices.insert(i as u64, seed_pose);
            g.edges.push(RawEdge {
                from: i as u64 - 1,
                to: i as u64,
                measurement: m,
                information: info_odo,
            });
            let key = (truth[i][0] as i64, truth[i][1] as i64);
            let earlier = visited.entry(key).or_default();
            if let Some(&j) = earlier.iter().rev().find(|&&j| i - j > 8)
                && rng.uniform() < closure_probability
            {
                let m = noisy(&mut rng, between(truth[j], truth[i]), lt, lr);
                g.edges.push(RawEdge {
                    from: j as u64,
                    to: i as u64,
                    measurement: m,
                    information: info_loop,
                });
            }
            earlier.push(i);
        }
        g.truth = Some(
            truth
                .into_iter()
                .enumerate()
                .map(|(i, p)| (i as u64, p))
                .collect(),
        );
        g
    }
}

// ---------------------------------------------------------------------------
// Pose-graph session: one LM trial per `step`, state carried between calls.
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverKind {
    SparseLdl,
    SparseCg,
    Dense,
}
impl SolverKind {
    fn from_code(c: u32) -> Self {
        match c {
            1 => Self::SparseCg,
            2 => Self::Dense,
            _ => Self::SparseLdl,
        }
    }
    fn linear_solver(self) -> LinearSolver {
        match self {
            // ropt's recommended pose-graph setup: block ordering and residual
            // checks suited to recorded information weights near 1e5.
            Self::SparseLdl => LoadedPoseGraph2::recommended_options().linear_solver,
            Self::SparseCg => LinearSolver::SparseCg(CgOptions {
                max_iterations: 10_000,
                relative_tolerance: 1e-8,
                absolute_tolerance: 1e-10,
            }),
            Self::Dense => LinearSolver::Dense,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepInfo {
    pub iteration: usize,
    pub cost: f64,
    pub trial_cost: f64,
    pub accepted: bool,
    pub damping: f64,
    pub gain_ratio: f64,
    pub gradient_norm: f64,
    pub step_norm: f64,
    pub linear_iterations: usize,
    pub done: bool,
    pub termination: u32,
}

fn termination_code(t: Termination) -> u32 {
    match t {
        Termination::Gradient => 1,
        Termination::Step => 2,
        Termination::Cost => 3,
        Termination::NoProgress => 4,
        Termination::MaxIterations => 5,
    }
}

pub struct Session {
    pub raw: RawGraph,
    loaded: LoadedPoseGraph2,
    keys: Vec<u64>,
    x: DVector<f64>,
    damping: f64,
    growth: f64,
    solver: SolverKind,
    pub info: StepInfo,
    pub initial_cost: f64,
    poses: Vec<f64>,
    truth: Vec<f64>,
    edges: Vec<u32>,
}
impl Session {
    pub fn new(raw: RawGraph, solver: SolverKind, huber: f64) -> Result<Self, String> {
        let data = PoseGraph2::from_reader(raw.to_g2o().as_bytes()).map_err(|e| e.to_string())?;
        let loss = (huber > 0.0).then_some(Loss::Huber(huber));
        let loaded = data
            .build_with_jacobians(loss, PoseJacobian::Analytic)
            .map_err(|e| e.to_string())?;
        let keys: Vec<u64> = loaded.variables.keys().copied().collect();
        let index: BTreeMap<u64, u32> = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, i as u32))
            .collect();
        let mut edges = Vec::with_capacity(raw.edges.len() * 3);
        for e in &raw.edges {
            edges.push(index[&e.from]);
            edges.push(index[&e.to]);
            edges.push(u32::from(e.from.abs_diff(e.to) != 1));
        }
        let truth = raw
            .truth
            .as_ref()
            .map(|t| keys.iter().flat_map(|k| t[k]).collect())
            .unwrap_or_default();
        let x = loaded.graph.initial();
        let mut session = Self {
            raw,
            loaded,
            keys,
            x,
            damping: LoadedPoseGraph2::recommended_options().initial_damping,
            growth: 2.0,
            solver,
            info: StepInfo::default(),
            initial_cost: f64::NAN,
            poses: Vec::new(),
            truth,
            edges,
        };
        session.refresh_poses()?;
        // Probe one trial only for its reported starting cost; the state is not advanced.
        let probe = solve_local(
            &session.loaded.graph,
            session.x.clone(),
            &Options {
                max_iterations: 1,
                linear_solver: solver.linear_solver(),
                ..Options::default()
            },
        );
        session.initial_cost = match probe {
            Ok(r) => r.initial_cost,
            Err(_) => f64::NAN,
        };
        session.info.cost = session.initial_cost;
        Ok(session)
    }
    fn refresh_poses(&mut self) -> Result<(), String> {
        let poses = self.loaded.poses(&self.x).map_err(|e| format!("{e:?}"))?;
        self.poses.clear();
        for k in &self.keys {
            let p = poses[k];
            self.poses
                .extend([p.translation.x, p.translation.y, p.rotation.log()]);
        }
        Ok(())
    }
    pub fn step(&mut self) -> Result<StepInfo, String> {
        if self.info.done {
            return Ok(self.info);
        }
        let options = Options {
            max_iterations: 1,
            initial_damping: self.damping,
            linear_solver: self.solver.linear_solver(),
            ..LoadedPoseGraph2::recommended_options()
        };
        let report = solve_local(&self.loaded.graph, self.x.clone(), &options)
            .map_err(|e| format!("{e:?}"))?;
        let mut info = StepInfo {
            iteration: self.info.iteration,
            cost: report.cost,
            trial_cost: report.cost,
            damping: self.damping,
            ..Default::default()
        };
        if let Some(it) = report.iterations.first() {
            info.iteration += 1;
            info.trial_cost = it.trial_cost;
            info.accepted = it.accepted;
            info.gain_ratio = it.gain_ratio;
            info.gradient_norm = it.gradient_norm;
            info.step_norm = it.step_norm;
            info.linear_iterations = it.linear_iterations;
            // Mirror ropt's LM damping schedule so stepping equals one long solve.
            if it.accepted {
                self.damping = (self.damping
                    * (1.0 - (2.0 * it.gain_ratio - 1.0).powi(3)).max(1.0 / 3.0))
                .max(1e-18);
                self.growth = 2.0;
            } else {
                self.damping *= self.growth;
                self.growth *= 2.0;
            }
        }
        if report.termination != Termination::MaxIterations {
            info.done = true;
            info.termination = termination_code(report.termination);
        } else if info.iteration >= 200 {
            info.done = true;
            info.termination = termination_code(Termination::MaxIterations);
        }
        self.x = report.x;
        self.info = info;
        self.refresh_poses()?;
        Ok(info)
    }
    pub fn poses(&self) -> &[f64] {
        &self.poses
    }
}

// ---------------------------------------------------------------------------
// 2D test functions: complete LM / GN traces from a clicked start point.
// ---------------------------------------------------------------------------
pub fn function_residuals(problem: u32, x: f64, y: f64) -> Vec<f64> {
    match problem {
        1 => vec![x * x + y - 11.0, x + y * y - 7.0],
        2 => vec![
            1.5 - x + x * y,
            2.25 - x + x * y * y,
            2.625 - x + x * y * y * y,
        ],
        3 => vec![
            -13.0 + x + ((5.0 - y) * y - 2.0) * y,
            -29.0 + x + ((y + 1.0) * y - 14.0) * y,
        ],
        _ => vec![10.0 * (y - x * x), 1.0 - x],
    }
}
pub fn function_cost(problem: u32, x: f64, y: f64) -> f64 {
    0.5 * function_residuals(problem, x, y)
        .iter()
        .map(|r| r * r)
        .sum::<f64>()
}

/// Rows of [x, y, cost, accepted, damping, gain_ratio]; row 0 is the start.
fn trace_with<const M: usize>(
    residual: impl Fn([Jet<2>; 2]) -> [Jet<2>; M],
    start: [f64; 2],
    gauss_newton: bool,
) -> (Vec<f64>, u32) {
    let residual = AutoDiff::<2, M, _>(residual);
    let mut x = DVector::from_vec(start.to_vec());
    let mut damping = Options::default().initial_damping;
    let mut growth = 2.0;
    let algorithm = if gauss_newton {
        Algorithm::GaussNewton
    } else {
        Algorithm::LevenbergMarquardt
    };
    let mut rows = Vec::new();
    let mut termination = 5;
    for i in 0..300 {
        let options = Options {
            max_iterations: 1,
            initial_damping: damping,
            algorithm,
            ..Options::default()
        };
        let report = match solve(&residual, x.clone(), &options) {
            Ok(r) => r,
            Err(_) => {
                termination = 6;
                break;
            }
        };
        if i == 0 {
            rows.extend([x[0], x[1], report.initial_cost, 1.0, damping, 0.0]);
        }
        if let Some(it) = report.iterations.first() {
            if it.accepted {
                damping = (damping * (1.0 - (2.0 * it.gain_ratio - 1.0).powi(3)).max(1.0 / 3.0))
                    .max(1e-18);
                growth = 2.0;
            } else {
                damping *= growth;
                growth *= 2.0;
            }
            // Rejected trials keep the accepted state, exactly like the solver.
            rows.extend([
                report.x[0],
                report.x[1],
                if it.accepted { it.trial_cost } else { it.cost },
                f64::from(u8::from(it.accepted)),
                it.damping,
                it.gain_ratio,
            ]);
        }
        x = report.x;
        if report.termination != Termination::MaxIterations {
            termination = termination_code(report.termination);
            break;
        }
    }
    (rows, termination)
}
pub fn function_trace(problem: u32, start: [f64; 2], gauss_newton: bool) -> (Vec<f64>, u32) {
    let c = Jet::<2>::constant;
    match problem {
        1 => trace_with(
            |v: [Jet<2>; 2]| {
                let [x, y] = v;
                [x * x + y - c(11.0), x + y * y - c(7.0)]
            },
            start,
            gauss_newton,
        ),
        2 => trace_with(
            |v: [Jet<2>; 2]| {
                let [x, y] = v;
                [
                    c(1.5) - x + x * y,
                    c(2.25) - x + x * y * y,
                    c(2.625) - x + x * y * y * y,
                ]
            },
            start,
            gauss_newton,
        ),
        3 => trace_with(
            |v: [Jet<2>; 2]| {
                let [x, y] = v;
                [
                    c(-13.0) + x + ((c(5.0) - y) * y - c(2.0)) * y,
                    c(-29.0) + x + ((y + c(1.0)) * y - c(14.0)) * y,
                ]
            },
            start,
            gauss_newton,
        ),
        _ => trace_with(
            |v: [Jet<2>; 2]| {
                let [x, y] = v;
                [c(10.0) * (y - x * x), c(1.0) - x]
            },
            start,
            gauss_newton,
        ),
    }
}

// ---------------------------------------------------------------------------
// Raw wasm ABI.
// ---------------------------------------------------------------------------
#[derive(Default)]
struct State {
    session: Option<Session>,
    pending: Option<RawGraph>,
    error: String,
    trace: Vec<f64>,
    step: [f64; 11],
    bench: Option<LoadedPoseGraph2>,
}
thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}
fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    STATE.with(|s| f(&mut s.borrow_mut()))
}
fn fail(state: &mut State, message: String) -> i32 {
    state.error = message;
    -1
}

/// Allocate `len` bytes for JavaScript to write into; free with [`ropt_free`].
#[unsafe(no_mangle)]
pub extern "C" fn ropt_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}
/// # Safety
/// `ptr`/`len` must come from a matching [`ropt_alloc`] call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ropt_free(ptr: *mut u8, len: usize) {
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len.max(1)) });
}
#[unsafe(no_mangle)]
pub extern "C" fn ropt_error_ptr() -> *const u8 {
    with(|s| s.error.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn ropt_error_len() -> usize {
    with(|s| s.error.len())
}

/// Parse a g2o document into the pending raw graph.
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pg_parse(ptr: *const u8, len: usize) -> i32 {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    with(|s| {
        match std::str::from_utf8(bytes)
            .map_err(|e| e.to_string())
            .and_then(RawGraph::parse)
        {
            Ok(g) => {
                s.pending = Some(g);
                s.pending.as_ref().map_or(0, |g| g.vertices.len() as i32)
            }
            Err(e) => fail(s, e),
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_generate(
    poses: u32,
    sigma_t: f64,
    sigma_r: f64,
    closure_probability: f64,
    seed: u32,
) -> i32 {
    with(|s| {
        let g = RawGraph::generate(
            poses as usize,
            sigma_t.max(1e-4),
            sigma_r.max(1e-5),
            closure_probability,
            u64::from(seed),
        );
        let n = g.vertices.len() as i32;
        s.pending = Some(g);
        n
    })
}
/// Seed mode 0 keeps file seeds, 1 dead-reckons noisy odometry, 2 jitters seeds.
#[unsafe(no_mangle)]
pub extern "C" fn pg_reseed(mode: u32, sigma_t: f64, sigma_r: f64, seed: u32) -> i32 {
    with(|s| {
        let Some(g) = s.pending.as_mut() else {
            return fail(s, "no graph loaded".into());
        };
        match mode {
            1 => g.reseed_dead_reckoning(u64::from(seed), sigma_t, sigma_r),
            2 => g.jitter(u64::from(seed), sigma_t, sigma_r),
            _ => {}
        }
        0
    })
}
/// Build the pending graph (file seeds, no robust loss, analytic Jacobians) for
/// [`pg_bench_solve`], so graph construction stays outside the timed region.
#[unsafe(no_mangle)]
pub extern "C" fn pg_bench_prepare() -> i32 {
    with(|s| {
        let Some(g) = s.pending.as_ref() else {
            return fail(s, "no graph loaded".into());
        };
        let built = PoseGraph2::from_reader(g.to_g2o().as_bytes())
            .map_err(|e| e.to_string())
            .and_then(|d| {
                d.build_with_jacobians(None, PoseJacobian::Analytic)
                    .map_err(|e| e.to_string())
            });
        match built {
            Ok(loaded) => {
                let n = loaded.variables.len() as i32;
                s.bench = Some(loaded);
                n
            }
            Err(e) => fail(s, e),
        }
    })
}
/// One full batch solve with the same options as the native
/// `benchmark_batch_se2` example (recommended pose-graph options, 100 iterations).
/// Writes `[iterations, initial cost, final cost, termination]` to the step buffer.
#[unsafe(no_mangle)]
pub extern "C" fn pg_bench_solve(cost_tolerance: f64) -> i32 {
    with(|s| {
        let Some(loaded) = s.bench.as_ref() else {
            return fail(s, "call pg_bench_prepare first".into());
        };
        let options = Options {
            max_iterations: 100,
            cost_tolerance,
            ..LoadedPoseGraph2::recommended_options()
        };
        match solve_local(&loaded.graph, loaded.graph.initial(), &options) {
            Ok(r) => {
                s.step[..4].copy_from_slice(&[
                    r.iterations.len() as f64,
                    r.initial_cost,
                    r.cost,
                    f64::from(termination_code(r.termination)),
                ]);
                0
            }
            Err(e) => fail(s, format!("{e:?}")),
        }
    })
}
/// Build a solver session from the pending graph (which is kept for resets).
#[unsafe(no_mangle)]
pub extern "C" fn pg_start(solver: u32, huber: f64) -> i32 {
    with(|s| {
        let Some(g) = s.pending.clone() else {
            return fail(s, "no graph loaded".into());
        };
        match Session::new(g, SolverKind::from_code(solver), huber) {
            Ok(session) => {
                let n = session.keys.len() as i32;
                s.session = Some(session);
                n
            }
            Err(e) => {
                s.session = None;
                fail(s, e)
            }
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_step() -> i32 {
    with(|s| {
        let Some(session) = s.session.as_mut() else {
            return fail(s, "no session".into());
        };
        match session.step() {
            Ok(i) => {
                s.step = [
                    i.iteration as f64,
                    i.cost,
                    i.trial_cost,
                    f64::from(u8::from(i.accepted)),
                    i.damping,
                    i.gain_ratio,
                    i.gradient_norm,
                    i.step_norm,
                    i.linear_iterations as f64,
                    f64::from(u8::from(i.done)),
                    f64::from(i.termination),
                ];
                i32::from(i.done)
            }
            Err(e) => fail(s, e),
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_step_ptr() -> *const f64 {
    with(|s| s.step.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_initial_cost() -> f64 {
    with(|s| s.session.as_ref().map_or(f64::NAN, |x| x.initial_cost))
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_pose_count() -> usize {
    with(|s| s.session.as_ref().map_or(0, |x| x.keys.len()))
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_poses_ptr() -> *const f64 {
    with(|s| {
        s.session
            .as_ref()
            .map_or(std::ptr::null(), |x| x.poses.as_ptr())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_truth_ptr() -> *const f64 {
    with(|s| {
        s.session
            .as_ref()
            .filter(|x| !x.truth.is_empty())
            .map_or(std::ptr::null(), |x| x.truth.as_ptr())
    })
}
/// Edge triples: (from index, to index, is_loop_closure).
#[unsafe(no_mangle)]
pub extern "C" fn pg_edge_count() -> usize {
    with(|s| s.session.as_ref().map_or(0, |x| x.edges.len() / 3))
}
#[unsafe(no_mangle)]
pub extern "C" fn pg_edges_ptr() -> *const u32 {
    with(|s| {
        s.session
            .as_ref()
            .map_or(std::ptr::null(), |x| x.edges.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn fn_cost(problem: u32, x: f64, y: f64) -> f64 {
    function_cost(problem, x, y)
}
/// Fill a contour grid of `nx * ny` log10 costs over the given box.
#[unsafe(no_mangle)]
pub extern "C" fn fn_grid(
    problem: u32,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    nx: u32,
    ny: u32,
) -> *const f64 {
    with(|s| {
        s.trace.clear();
        for j in 0..ny {
            let y = y1 + (y0 - y1) * f64::from(j) / f64::from(ny.max(2) - 1);
            for i in 0..nx {
                let x = x0 + (x1 - x0) * f64::from(i) / f64::from(nx.max(2) - 1);
                s.trace.push((function_cost(problem, x, y) + 1e-12).log10());
            }
        }
        s.trace.as_ptr()
    })
}
/// Run a full trace; returns the row count (6 f64 per row) and sets termination.
#[unsafe(no_mangle)]
pub extern "C" fn fn_trace(problem: u32, x: f64, y: f64, gauss_newton: u32) -> i32 {
    with(|s| {
        let (rows, termination) = function_trace(problem, [x, y], gauss_newton != 0);
        s.trace = rows;
        s.step[10] = f64::from(termination);
        (s.trace.len() / 6) as i32
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn fn_trace_ptr() -> *const f64 {
    with(|s| s.trace.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn fn_termination() -> u32 {
    with(|s| s.step[10] as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rosenbrock_trace_converges_like_full_solve() {
        let (rows, t) = function_trace(0, [-1.2, 1.0], false);
        let last = &rows[rows.len() - 6..];
        assert!((last[0] - 1.0).abs() < 1e-6 && (last[1] - 1.0).abs() < 1e-6);
        assert_ne!(t, 6);
        assert!((rows[2] - function_cost(0, -1.2, 1.0)).abs() < 1e-12);
    }

    #[test]
    fn sample_loop_converges() {
        let text = include_str!("../../ropt/tests/data/loop_se2.g2o");
        let raw = RawGraph::parse(text).unwrap();
        let mut s = Session::new(raw, SolverKind::SparseLdl, 0.0).unwrap();
        for _ in 0..100 {
            if s.step().unwrap().done {
                break;
            }
        }
        assert!(s.info.done);
        assert!(s.info.cost < 1e-10, "cost {}", s.info.cost);
    }

    #[test]
    fn generated_world_optimizes_and_edges_only_files_get_seeds() {
        let mut raw = RawGraph::generate(200, 0.05, 0.02, 0.5, 7);
        raw.reseed_dead_reckoning(3, 0.0, 0.0);
        let mut s = Session::new(raw.clone(), SolverKind::SparseLdl, 0.0).unwrap();
        let start = s.initial_cost;
        while !s.step().unwrap().done {}
        assert!(s.info.cost < 0.01 * start, "{} -> {}", start, s.info.cost);

        let mut edges_only = raw.to_g2o();
        edges_only = edges_only
            .lines()
            .filter(|l| !l.starts_with("VERTEX"))
            .collect::<Vec<_>>()
            .join("\n");
        let parsed = RawGraph::parse(&edges_only).unwrap();
        assert_eq!(parsed.vertices.len(), raw.vertices.len());
    }

    #[test]
    fn se2_helpers_roundtrip() {
        let a = [1.0, -2.0, 0.7];
        let b = [0.3, 0.4, -2.5];
        let r = compose(a, between(a, b));
        for k in 0..3 {
            assert!((r[k] - b[k]).abs() < 1e-12);
        }
    }
}
