#include "VisualNNBridge.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <thread>
#include <cstdio>

#include <boost/filesystem.hpp>

#include "feat/Feature.h"
#include "utils/print.h"

using namespace ov_core;
using namespace ov_msckf;

VisualNNBridge::VisualNNBridge(const VioManagerOptions &params,
                               const std::shared_ptr<FeatureDatabase> &feat_db)
    : params_(params), feat_db_(feat_db) {
  tmp_dir_ = params_.visnn_tmp_dir;
}

VisualNNResult VisualNNBridge::run_for_frame(double timestamp, const CameraData &message) {
  VisualNNResult result;

  if (tmp_dir_.empty()) {
    return result;
  }

  boost::filesystem::create_directories(tmp_dir_);

  std::ostringstream oss;
  oss.setf(std::ios::fixed, std::ios::floatfield);
  oss.precision(6);
  oss << tmp_dir_ << "/vis_" << timestamp;
  const std::string base = oss.str();
  const std::string bin_path = base + ".bin";
  const std::string txt_path = base + ".txt";

  int K = 0;
  if (!write_bin(bin_path, timestamp, message, K) || K <= 0) {
    return result;
  }

  const int max_wait_ms = 50;
  const int sleep_step_ms = 1;
  int waited = 0;
  while (waited < max_wait_ms) {
    if (boost::filesystem::exists(txt_path)) {
      if (read_txt(txt_path, K, result) && result.valid) {
        try {
          if (boost::filesystem::exists(bin_path)) {
            boost::filesystem::remove(bin_path);
          }
        } catch (...) {
        }
        try {
          boost::filesystem::remove(txt_path);
        } catch (...) {
        }
        return result;
      }
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_step_ms));
    waited += sleep_step_ms;
  }

  return result;
}

bool VisualNNBridge::write_bin(const std::string &bin_path, double timestamp, const CameraData &message, int &K_out) const {
  K_out = 0;

  if (feat_db_ == nullptr) {
    return false;
  }

  std::vector<std::shared_ptr<Feature>> feats = feat_db_->features_containing(timestamp, false, true);
  if (feats.empty()) {
    return false;
  }

  size_t cam_id = static_cast<size_t>(message.sensor_ids.at(0));

  struct PatchInfo {
    int u;
    int v;
    float u_norm;
    float v_norm;
  };
  std::vector<PatchInfo> patch_infos;

  for (const auto &feat : feats) {
    auto it_cam = feat->uvs.find(cam_id);
    auto it_cam_norm = feat->uvs_norm.find(cam_id);
    auto it_time = feat->timestamps.find(cam_id);
    if (it_cam == feat->uvs.end() || it_cam_norm == feat->uvs_norm.end() || it_time == feat->timestamps.end()) {
      continue;
    }
    const auto &uvs = it_cam->second;
    const auto &uvs_norm = it_cam_norm->second;
    const auto &times = it_time->second;
    if (uvs.size() != uvs_norm.size() || uvs.size() != times.size()) {
      continue;
    }
    for (size_t i = 0; i < times.size(); ++i) {
      if (std::abs(times[i] - timestamp) < 1e-6) {
        int u = static_cast<int>(std::round(uvs[i](0)));
        int v = static_cast<int>(std::round(uvs[i](1)));
        float u_n = static_cast<float>(uvs_norm[i](0));
        float v_n = static_cast<float>(uvs_norm[i](1));
        patch_infos.push_back({u, v, u_n, v_n});
        break;
      }
    }
  }

  if (patch_infos.empty()) {
    return false;
  }

  const int H = 32;
  const int W = 32;
  const int C = 2;

  K_out = static_cast<int>(patch_infos.size());

  const std::string tmp_path = bin_path + ".tmp";

  std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    return false;
  }

  int header[4] = {K_out, C, H, W};
  ofs.write(reinterpret_cast<const char *>(header), sizeof(header));

  const cv::Mat &img = message.images.at(0);

  std::vector<float> geoms;
  geoms.reserve(static_cast<size_t>(K_out) * 7);

  for (int idx = 0; idx < K_out; ++idx) {
    const PatchInfo &p = patch_infos[static_cast<size_t>(idx)];

    int u0 = std::max(0, p.u - W / 2);
    int v0 = std::max(0, p.v - H / 2);
    int u1 = std::min(img.cols, u0 + W);
    int v1 = std::min(img.rows, v0 + H);
    cv::Rect roi(u0, v0, u1 - u0, v1 - v0);
    cv::Mat patch = cv::Mat::zeros(H, W, CV_8UC1);
    if (roi.width > 0 && roi.height > 0) {
      img(roi).copyTo(patch(cv::Rect(0, 0, roi.width, roi.height)));
    }

    for (int c = 0; c < C; ++c) {
      ofs.write(reinterpret_cast<const char *>(patch.data), H * W * sizeof(uint8_t));
    }

    float u_n = p.u_norm;
    float v_n = p.v_norm;
    float radius_n = std::sqrt(u_n * u_n + v_n * v_n);

    cv::Mat gx, gy;
    cv::Sobel(patch, gx, CV_32F, 1, 0, 3);
    cv::Sobel(patch, gy, CV_32F, 0, 1, 3);
    cv::Mat mag;
    cv::magnitude(gx, gy, mag);
    float grad_mean1 = static_cast<float>(cv::mean(mag)[0]);

    cv::Mat corn;
    cv::cornerMinEigenVal(patch, corn, 3, 3);
    float corner_score1 = static_cast<float>(cv::mean(corn)[0]);

    float mean_lum1 = static_cast<float>(cv::mean(patch)[0]);

    float token_rank = 0.0f;
    if (K_out > 0) {
      token_rank = static_cast<float>(idx) / static_cast<float>(K_out);
    }

    geoms.push_back(u_n);
    geoms.push_back(v_n);
    geoms.push_back(radius_n);
    geoms.push_back(grad_mean1);
    geoms.push_back(corner_score1);
    geoms.push_back(mean_lum1);
    geoms.push_back(token_rank);
  }

  if (!geoms.empty()) {
    ofs.write(reinterpret_cast<const char *>(geoms.data()), geoms.size() * sizeof(float));
  }

  if (!ofs.good()) {
    ofs.close();
    std::remove(tmp_path.c_str());
    return false;
  }

  ofs.close();

  if (std::rename(tmp_path.c_str(), bin_path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    return false;
  }

  return true;
}

bool VisualNNBridge::read_txt(const std::string &txt_path, int K_expect, VisualNNResult &out) const {
  std::ifstream ifs(txt_path);
  if (!ifs.is_open()) {
    return false;
  }

  int K_txt = 0;
  ifs >> K_txt;
  if (!ifs.good() || K_txt <= 0) {
    return false;
  }

  double vx = 0.0;
  double vy = 0.0;
  double q = 1.0;

  if (!(ifs >> vx >> vy >> q)) {
    return false;
  }

  if (vx <= 0.0 || vy <= 0.0) {
    return false;
  }

  out.valid = true;
  out.vx = vx;
  out.vy = vy;
  out.q = q;
  return true;
}
