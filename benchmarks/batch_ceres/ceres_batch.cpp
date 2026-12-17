// Native Ceres batch SE2 pose-graph timing for benchmarks/BATCH_GTSAM.md.
//
// The residual is exactly ropt's g2o-coordinate SE2 error:
//   r = [R_z^T (R_a^T (t_b - t_a) - t_z), wrap(theta_b - theta_a - theta_z)]
// whitened by U with information = U^T U, so costs (0.5 * sum r^2) are directly
// comparable with ropt. The smallest vertex is held constant. Only
// ceres::Solve is timed; parsing and problem construction are excluded.
// Prints one JSON object per timed repeat.
#include <ceres/ceres.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <chrono>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

template <typename T>
T Wrap(const T& a) {
  using std::atan2, std::cos, std::sin;
  return atan2(sin(a), cos(a));
}

struct Edge {
  long from, to;
  double z[3];
  Eigen::Matrix3d sqrt_information;  // U with information = U^T U
};

// Autodiff functor (idiomatic Ceres).
struct RelativePose2 {
  explicit RelativePose2(const Edge& e) : e_(e) {}
  template <typename T>
  bool operator()(const T* a, const T* b, T* out) const {
    using std::cos, std::sin;
    const T ca = cos(a[2]), sa = sin(a[2]);
    const T dx = b[0] - a[0], dy = b[1] - a[1];
    const T qx = ca * dx + sa * dy - e_.z[0];
    const T qy = -sa * dx + ca * dy - e_.z[1];
    const double cz = std::cos(e_.z[2]), sz = std::sin(e_.z[2]);
    Eigen::Matrix<T, 3, 1> r(cz * qx + sz * qy, -sz * qx + cz * qy,
                             Wrap(b[2] - a[2] - T(e_.z[2])));
    Eigen::Map<Eigen::Matrix<T, 3, 1>> w(out);
    w = e_.sqrt_information.template cast<T>() * r;
    return true;
  }
  Edge e_;
};

// Hand-written Jacobians of the same residual (matches ropt's analytic factor).
class RelativePose2Analytic : public ceres::SizedCostFunction<3, 3, 3> {
 public:
  explicit RelativePose2Analytic(const Edge& e) : e_(e) {}
  bool Evaluate(double const* const* p, double* out, double** jac) const override {
    const double *a = p[0], *b = p[1];
    const double ca = std::cos(a[2]), sa = std::sin(a[2]);
    const double cz = std::cos(e_.z[2]), sz = std::sin(e_.z[2]);
    const double dx = b[0] - a[0], dy = b[1] - a[1];
    const double qx = ca * dx + sa * dy, qy = -sa * dx + ca * dy;
    const double x = qx - e_.z[0], y = qy - e_.z[1];
    const Eigen::Vector3d r(cz * x + sz * y, -sz * x + cz * y,
                            Wrap(b[2] - a[2] - e_.z[2]));
    Eigen::Map<Eigen::Vector3d> residual(out);
    residual = e_.sqrt_information * r;
    if (jac) {
      // d(qx,qy)/d(ta) = (qy, -qx); world-frame translation derivatives rotate by R_a^T.
      Eigen::Matrix3d ja, jb;
      const double c = cz * ca - sz * sa, s = cz * sa + sz * ca;  // R_z^T R_a^T rows
      jb << c, s, 0, -s, c, 0, 0, 0, 1;
      ja << -c, -s, cz * qy - sz * qx, s, -c, -sz * qy - cz * qx, 0, 0, -1;
      using RowMajor3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
      if (jac[0]) {
        Eigen::Map<RowMajor3> j(jac[0]);
        j = e_.sqrt_information * ja;
      }
      if (jac[1]) {
        Eigen::Map<RowMajor3> j(jac[1]);
        j = e_.sqrt_information * jb;
      }
    }
    return true;
  }

 private:
  Edge e_;
};

bool Load(const std::string& path, std::map<long, std::array<double, 3>>* vertices,
          std::vector<Edge>* edges) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string tag;
    if (!(s >> tag) || tag[0] == '#') continue;
    if (tag == "VERTEX_SE2") {
      long id;
      std::array<double, 3> v;
      s >> id >> v[0] >> v[1] >> v[2];
      (*vertices)[id] = v;
    } else if (tag == "EDGE_SE2") {
      Edge e;
      double i11, i12, i13, i22, i23, i33;
      s >> e.from >> e.to >> e.z[0] >> e.z[1] >> e.z[2] >> i11 >> i12 >> i13 >> i22 >> i23 >> i33;
      Eigen::Matrix3d info;
      info << i11, i12, i13, i12, i22, i23, i13, i23, i33;
      Eigen::LLT<Eigen::Matrix3d> llt(info);
      if (llt.info() != Eigen::Success) return false;
      e.sqrt_information = llt.matrixL().transpose();
      edges->push_back(e);
    } else {
      std::cerr << "unsupported record " << tag << "\n";
      return false;
    }
  }
  return !vertices->empty() && !edges->empty();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: ceres_batch INPUT.g2o [--repeats N] [--warmup N] [--function-tolerance T]"
                 " [--max-iterations N] [--analytic] [--initial-radius R] [--output poses.g2o]\n";
    return 2;
  }
  std::string input = argv[1], output;
  int repeats = 5, warmup = 1, max_iterations = 100;
  double tolerance = 1e-5, radius = 1e4;
  bool analytic = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--repeats") repeats = std::stoi(argv[++i]);
    else if (a == "--warmup") warmup = std::stoi(argv[++i]);
    else if (a == "--function-tolerance") tolerance = std::stod(argv[++i]);
    else if (a == "--max-iterations") max_iterations = std::stoi(argv[++i]);
    else if (a == "--initial-radius") radius = std::stod(argv[++i]);
    else if (a == "--analytic") analytic = true;
    else if (a == "--output") output = argv[++i];
    else { std::cerr << "unknown argument " << a << "\n"; return 2; }
  }
  std::map<long, std::array<double, 3>> seeds;
  std::vector<Edge> edges;
  if (!Load(input, &seeds, &edges)) { std::cerr << "failed to read " << input << "\n"; return 1; }
  std::map<long, std::array<double, 3>> poses;
  for (int k = 0; k < warmup + repeats; ++k) {
    poses = seeds;
    ceres::Problem::Options problem_options;
    ceres::Problem problem(problem_options);
    for (const Edge& e : edges) {
      ceres::CostFunction* f =
          analytic ? static_cast<ceres::CostFunction*>(new RelativePose2Analytic(e))
                   : new ceres::AutoDiffCostFunction<RelativePose2, 3, 3, 3>(new RelativePose2(e));
      problem.AddResidualBlock(f, nullptr, poses[e.from].data(), poses[e.to].data());
    }
    problem.SetParameterBlockConstant(poses.begin()->second.data());
    ceres::Solver::Options o;
    o.minimizer_type = ceres::TRUST_REGION;
    o.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    o.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    o.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
    o.num_threads = 1;
    o.max_num_iterations = max_iterations;
    o.function_tolerance = tolerance;
    o.gradient_tolerance = 1e-10;
    o.parameter_tolerance = 1e-10;
    o.initial_trust_region_radius = radius;
    o.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    const auto start = std::chrono::steady_clock::now();
    ceres::Solve(o, &problem, &summary);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (k >= warmup) {
      std::printf(
          "{\"solver\":\"ceres-lm%s\",\"input\":\"%s\",\"seconds\":%.9e,\"initial_cost\":%.17e,"
          "\"final_cost\":%.17e,\"iterations\":%d,\"termination\":\"%s\",\"usable\":%s}\n",
          analytic ? "-analytic" : "", input.c_str(), seconds, summary.initial_cost,
          summary.final_cost, static_cast<int>(summary.iterations.size()) - 1,
          ceres::TerminationTypeToString(summary.termination_type),
          summary.IsSolutionUsable() ? "true" : "false");
      std::fflush(stdout);
      if (getenv("CERES_TRACE")) {
        std::fprintf(stderr, "%s\n", summary.message.c_str());
        for (const auto& it : summary.iterations)
          std::fprintf(stderr, "it %d cost %.10e change %.3e |g| %.3e |step| %.3e radius %.3e linear %d\n",
                       it.iteration, it.cost, it.cost_change, it.gradient_max_norm, it.step_norm,
                       it.trust_region_radius, it.linear_solver_iterations);
      }
    }
  }
  if (!output.empty()) {
    std::FILE* f = std::fopen(output.c_str(), "w");
    for (const auto& [id, p] : poses)
      std::fprintf(f, "VERTEX_SE2 %ld %.17e %.17e %.17e\n", id, p[0], p[1], Wrap(p[2]));
    std::fclose(f);
  }
  return 0;
}
