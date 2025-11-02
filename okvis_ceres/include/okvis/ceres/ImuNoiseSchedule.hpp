#pragma once
#include <memory>
#include <Eigen/Core>
#include <okvis/Time.hpp>

namespace okvis {
namespace ceres {

struct ImuNoiseSample {
  okvis::Time t0, t1;                 // time range of the integration step
  Eigen::Vector3d sigma_g_c;          // [rad/s]/sqrt(Hz)   continuous density per-axis
  Eigen::Vector3d sigma_a_c;          // [m/s^2]/sqrt(Hz)   continuous density per-axis
  Eigen::Vector3d alpha_g = Eigen::Vector3d::Ones(); // optional scale if densities unavailable
  Eigen::Vector3d alpha_a = Eigen::Vector3d::Ones(); // optional scale if densities unavailable
};

// Minimal interface for time-varying IMU noise schedule
class ImuNoiseSchedule {
 public:
  using Ptr = std::shared_ptr<ImuNoiseSchedule>;
  virtual ~ImuNoiseSchedule() = default;

  // Query densities (preferred) or scaling factors for [t0,t1].
  // Return true if sigma_g_c/sigma_a_c are provided; otherwise, outputs may be ignored and
  // alpha_g_out/alpha_a_out can be used as multiplicative scalars.
  virtual bool query(const okvis::Time& t0, const okvis::Time& t1,
                     Eigen::Vector3d* sigma_g_c,
                     Eigen::Vector3d* sigma_a_c,
                     Eigen::Vector3d* alpha_g_out = nullptr,
                     Eigen::Vector3d* alpha_a_out = nullptr) const = 0;
};

} // namespace ceres
} // namespace okvis
