#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "VioManagerOptions.h"
#include "feat/FeatureDatabase.h"
#include "utils/sensor_data.h"

namespace ov_msckf {

struct VisualNNResult {
  bool valid = false;
  double vx = 0.0;
  double vy = 0.0;
  double q = 1.0;
};

class VisualNNBridge {
public:
  VisualNNBridge(const VioManagerOptions &params,
                 const std::shared_ptr<ov_core::FeatureDatabase> &feat_db);

  VisualNNResult run_for_frame(double timestamp, const ov_core::CameraData &message);

private:
  bool write_bin(const std::string &bin_path, double timestamp,
                 const ov_core::CameraData &message, int &K_out) const;
  bool read_txt(const std::string &txt_path, int K_expect, VisualNNResult &out) const;

  const VioManagerOptions &params_;
  std::shared_ptr<ov_core::FeatureDatabase> feat_db_;

  std::string tmp_dir_;
};

} // namespace ov_msckf
