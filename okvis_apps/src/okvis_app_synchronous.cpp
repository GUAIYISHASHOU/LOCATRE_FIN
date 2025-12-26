/*********************************************************************************
 *  OKVIS - Open Keyframe-based Visual-Inertial SLAM
 *  Copyright (c) 2015, Autonomous Systems Lab / ETH Zurich
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 * 
 *   * Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *   * Neither the name of Autonomous Systems Lab / ETH Zurich nor the names of
 *     its contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 *  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 *  Created on: Jun 26, 2013
 *      Author: Stefan Leutenegger (s.leutenegger@imperial.ac.uk)
 *    Modified: Andreas Forster (an.forster@gmail.com)
 *********************************************************************************/

/**
 * @file okvis_app_synchronous.cpp
 * @brief This file processes a dataset.
 
 This node goes through a dataset in order and waits until all processing is done
 before adding a new message to algorithm

 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#include <iostream>
#include <fstream>
#include <stdlib.h>
#include <memory>
#include <string>
#include <functional>
#include <atomic>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <vector>
#include <sstream>
#include <cmath>
#include <iomanip>
#include <boost/filesystem.hpp>
#include <signal.h>
#include <thread>
#include <chrono>

#include <Eigen/Core>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-virtual-dtor"
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#include <opencv2/opencv.hpp>
#pragma GCC diagnostic pop
#include <okvis/VioParametersReader.hpp>
#include <okvis/ThreadedKFVio.hpp>

#include <boost/filesystem.hpp>

class PoseViewer
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  constexpr static const double imageSize = 500.0;
  PoseViewer()
  {
    cv::namedWindow("OKVIS Top View");
    _image.create(imageSize, imageSize, CV_8UC3);
    drawing_ = false;
    showing_ = false;
  }
  // this we can register as a callback
  void publishFullStateAsCallback(
      const okvis::Time & /*t*/, const okvis::kinematics::Transformation & T_WS,
      const Eigen::Matrix<double, 9, 1> & speedAndBiases,
      const Eigen::Matrix<double, 3, 1> & /*omega_S*/)
  {

    // just append the path
    Eigen::Vector3d r = T_WS.r();
    Eigen::Matrix3d C = T_WS.C();
    _path.push_back(cv::Point2d(r[0], r[1]));
    _heights.push_back(r[2]);
    // maintain scaling
    if (r[0] - _frameScale < _min_x)
      _min_x = r[0] - _frameScale;
    if (r[1] - _frameScale < _min_y)
      _min_y = r[1] - _frameScale;
    if (r[2] < _min_z)
      _min_z = r[2];
    if (r[0] + _frameScale > _max_x)
      _max_x = r[0] + _frameScale;
    if (r[1] + _frameScale > _max_y)
      _max_y = r[1] + _frameScale;
    if (r[2] > _max_z)
      _max_z = r[2];
    _scale = std::min(imageSize / (_max_x - _min_x), imageSize / (_max_y - _min_y));

    // draw it
    while (showing_) {
    }
    drawing_ = true;
    // erase
    _image.setTo(cv::Scalar(10, 10, 10));
    drawPath();
    // draw axes
    Eigen::Vector3d e_x = C.col(0);
    Eigen::Vector3d e_y = C.col(1);
    Eigen::Vector3d e_z = C.col(2);
    cv::line(
        _image,
        convertToImageCoordinates(_path.back()),
        convertToImageCoordinates(
            _path.back() + cv::Point2d(e_x[0], e_x[1]) * _frameScale),
        cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
    cv::line(
        _image,
        convertToImageCoordinates(_path.back()),
        convertToImageCoordinates(
            _path.back() + cv::Point2d(e_y[0], e_y[1]) * _frameScale),
        cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    cv::line(
        _image,
        convertToImageCoordinates(_path.back()),
        convertToImageCoordinates(
            _path.back() + cv::Point2d(e_z[0], e_z[1]) * _frameScale),
        cv::Scalar(255, 0, 0), 1, cv::LINE_AA);

    // some text:
    std::stringstream postext;
    postext << "position = [" << r[0] << ", " << r[1] << ", " << r[2] << "]";
    cv::putText(_image, postext.str(), cv::Point(15,15),
                cv::FONT_HERSHEY_COMPLEX, 0.5, cv::Scalar(255,255,255), 1);
    std::stringstream veltext;
    veltext << "velocity = [" << speedAndBiases[0] << ", " << speedAndBiases[1] << ", " << speedAndBiases[2] << "]";
    cv::putText(_image, veltext.str(), cv::Point(15,35),
                    cv::FONT_HERSHEY_COMPLEX, 0.5, cv::Scalar(255,255,255), 1);

    drawing_ = false; // notify
  }
  void display()
  {
    while (drawing_) {
    }
    showing_ = true;
    cv::imshow("OKVIS Top View", _image);
    showing_ = false;
    cv::waitKey(1);
  }
 private:
  cv::Point2d convertToImageCoordinates(const cv::Point2d & pointInMeters) const
  {
    cv::Point2d pt = (pointInMeters - cv::Point2d(_min_x, _min_y)) * _scale;
    return cv::Point2d(pt.x, imageSize - pt.y); // reverse y for more intuitive top-down plot
  }
  void drawPath()
  {
    for (size_t i = 0; i + 1 < _path.size(); ) {
      cv::Point2d p0 = convertToImageCoordinates(_path[i]);
      cv::Point2d p1 = convertToImageCoordinates(_path[i + 1]);
      cv::Point2d diff = p1-p0;
      if(diff.dot(diff)<2.0){
        _path.erase(_path.begin() + i + 1);  // clean short segment
        _heights.erase(_heights.begin() + i + 1);
        continue;
      }
      double rel_height = (_heights[i] - _min_z + _heights[i + 1] - _min_z)
                      * 0.5 / (_max_z - _min_z);
      cv::line(
          _image,
          p0,
          p1,
          rel_height * cv::Scalar(255, 0, 0)
              + (1.0 - rel_height) * cv::Scalar(0, 0, 255),
          1, cv::LINE_AA);
      i++;
    }
  }
  cv::Mat _image;
  std::vector<cv::Point2d> _path;
  std::vector<double> _heights;
  double _scale = 1.0;
  double _min_x = -0.5;
  double _min_y = -0.5;
  double _min_z = -0.5;
  double _max_x = 0.5;
  double _max_y = 0.5;
  double _max_z = 0.5;
  const double _frameScale = 0.2;  // [m]
  std::atomic_bool drawing_;
  std::atomic_bool showing_;
};

// this is just a workbench. most of the stuff here will go into the Frontend class.
static std::atomic_bool g_stop(false);
static void sigint_handler(int){ g_stop.store(true); }

namespace {

struct NullSchedule : public okvis::ceres::ImuNoiseSchedule {
  bool query(const okvis::Time& t0, const okvis::Time& t1,
             Eigen::Vector3d* sigma_g_c,
             Eigen::Vector3d* sigma_a_c,
             Eigen::Vector3d* alpha_g_out = nullptr,
             Eigen::Vector3d* alpha_a_out = nullptr) const override {
    return false;
  }
};

class PerAxisTableSchedule : public okvis::ceres::ImuNoiseSchedule {
 public:
  struct Interval {
    okvis::Time t0;
    okvis::Time t1;
    Eigen::Vector3d sgg; // [rad/s]/sqrt(Hz)
    Eigen::Vector3d saa; // [m/s^2]/sqrt(Hz)
  };
  explicit PerAxisTableSchedule(std::vector<Interval> intervals)
      : intervals_(std::move(intervals)) {}
  bool query(const okvis::Time& t0, const okvis::Time& t1,
             Eigen::Vector3d* sigma_g_c,
             Eigen::Vector3d* sigma_a_c,
             Eigen::Vector3d* alpha_g_out = nullptr,
             Eigen::Vector3d* alpha_a_out = nullptr) const override {
    size_t best = intervals_.size();
    double bestOverlap = -1.0;
    for (size_t i = 0; i < intervals_.size(); ++i) {
      const okvis::Time& a0 = intervals_[i].t0;
      const okvis::Time& a1 = intervals_[i].t1;
      const double l = std::max(0.0, std::min((t1 - a0).toSec(), (a1 - a0).toSec()) - std::max(0.0, (t0 - a0).toSec()));
      if (l > bestOverlap) { bestOverlap = l; best = i; }
    }
    if (best == intervals_.size()) return false;
    if (sigma_g_c) *sigma_g_c = intervals_[best].sgg;
    if (sigma_a_c) *sigma_a_c = intervals_[best].saa;
    if (alpha_g_out) *alpha_g_out = Eigen::Vector3d::Ones();
    if (alpha_a_out) *alpha_a_out = Eigen::Vector3d::Ones();
    return true;
  }
 private:
  std::vector<Interval> intervals_;
};

static std::string toWslPathIfNeeded(const std::string& pyCmd, const std::string& winPath) {
    auto toWsl = [](const std::string& p) -> std::string {
        if (p.empty()) return p;
        if (p[0] == '/' || (p.size() > 1 && p[0] == '.' && (p[1] == '/' || p[1] == '\\'))) {
            std::string posix = p; std::replace(posix.begin(), posix.end(), '\\', '/'); return posix;
        }
        if (p.size() >= 2 && p[1] == ':') {
            char dl = (char)std::tolower(p[0]);
            std::string rest = p.substr(2);
            std::replace(rest.begin(), rest.end(), '\\', '/');
            if (!rest.empty() && (rest[0] == '/' || rest[0] == '\\')) rest = rest.substr(1);
            return std::string("/mnt/") + dl + "/" + rest;
        }
        std::string posix = p; std::replace(posix.begin(), posix.end(), '\\', '/'); return posix;
    };
    bool useWsl = (pyCmd.rfind("wsl", 0) == 0);
    return useWsl ? toWsl(winPath) : winPath;
}

static std::shared_ptr<okvis::ceres::ImuNoiseSchedule> BuildImuScheduleFromPython(
    const okvis::ImuMeasurementDeque& imu,
    const okvis::Time& t0,
    const okvis::Time& t1,
    const okvis::VioParameters& parameters) {
  if (imu.size() < 2) return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
  namespace fs = boost::filesystem;
  fs::path base = fs::current_path();
  fs::path script = base / "../imu_uncertainty/predict_once.py";
  if (!fs::exists(script)) script = base / "imu_uncertainty/predict_once.py";
  if (!fs::exists(script)) {
    return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
  }
  fs::path fold_root = base / "../imu_uncertainty/imu_mh";
  if (!fs::exists(fold_root)) fold_root = base / "imu_uncertainty/imu_mh";
  fs::path tmpdir = base / "../imu_uncertainty/tmp";
  if (!fs::exists(tmpdir)) tmpdir = base / "imu_uncertainty/tmp";
  if (!fs::exists(tmpdir)) fs::create_directories(tmpdir);

  std::stringstream inBinSs; inBinSs << (tmpdir / (std::to_string(t0.sec) + "_" + std::to_string(t0.nsec) + ".bin")).string();
  std::stringstream outTxtSs; outTxtSs << (tmpdir / (std::to_string(t0.sec) + "_" + std::to_string(t0.nsec) + ".txt")).string();
  std::string inBin = inBinSs.str();
  std::string outTxt = outTxtSs.str();

  // Prepare per-sample arrays
  const int K = static_cast<int>(imu.size());
  std::vector<int64_t> tns(K);
  std::vector<double> gx(K), gy(K), gz(K), ax(K), ay(K), az(K);
  for (int i = 0; i < K; ++i) {
    const okvis::ImuMeasurement& m = imu[i];
    tns[i] = static_cast<int64_t>(m.timeStamp.sec) * 1000000000ll + static_cast<int64_t>(m.timeStamp.nsec);
    gx[i] = m.measurement.gyroscopes[0];
    gy[i] = m.measurement.gyroscopes[1];
    gz[i] = m.measurement.gyroscopes[2];
    ax[i] = m.measurement.accelerometers[0];
    ay[i] = m.measurement.accelerometers[1];
    az[i] = m.measurement.accelerometers[2];
  }
  bool okAll = false;

  {
    std::ifstream fcheckExisting(outTxt);
    if (fcheckExisting.good()) {
      int kread = -1;
      fcheckExisting >> kread;
      if (kread == K) {
        okAll = true;
      }
    }
  }

  if (!okAll) {
    // Write binary: [int32 K][int64 times K][gx K][gy K][gz K][ax K][ay K][az K]
    try {
      std::ofstream f(inBin, std::ios::binary);
      int32_t Ki = K;
      f.write(reinterpret_cast<const char*>(&Ki), sizeof(int32_t));
      f.write(reinterpret_cast<const char*>(tns.data()), sizeof(int64_t) * K);
      f.write(reinterpret_cast<const char*>(gx.data()), sizeof(double) * K);
      f.write(reinterpret_cast<const char*>(gy.data()), sizeof(double) * K);
      f.write(reinterpret_cast<const char*>(gz.data()), sizeof(double) * K);
      f.write(reinterpret_cast<const char*>(ax.data()), sizeof(double) * K);
      f.write(reinterpret_cast<const char*>(ay.data()), sizeof(double) * K);
      f.write(reinterpret_cast<const char*>(az.data()), sizeof(double) * K);
      f.close();
    } catch(...) {
      return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
    }

    const char* pyEnv = std::getenv("OKVIS_PYTHON_CMD");
    std::string pyCmd = pyEnv ? std::string(pyEnv) : std::string("python");
    auto absScript = fs::absolute(script).string();
    const char* imuFoldEnv = std::getenv("OKVIS_IMU_FOLD_ROOT");
    std::string absFold = (imuFoldEnv && imuFoldEnv[0]) ? std::string(imuFoldEnv)
                                                        : fs::absolute(fold_root).string();
    auto absInBin = fs::absolute(inBin).string();
    auto absOutTxt = fs::absolute(outTxt).string();
    std::string scriptArg = toWslPathIfNeeded(pyCmd, absScript);
    std::string foldArg = toWslPathIfNeeded(pyCmd, absFold);
    std::string inArg = toWslPathIfNeeded(pyCmd, absInBin);
    std::string outArg = toWslPathIfNeeded(pyCmd, absOutTxt);

    // Daemon mode: if enabled, we do not spawn python; a resident server will write the txt.
    bool useDaemon = false;
    if (const char* d = std::getenv("OKVIS_NN_DAEMON")) {
      std::string ds(d);
      useDaemon = (ds == "1" || ds == "true" || ds == "TRUE");
    }
    int waitMs = 1500; // default 1.5s
    if (const char* w = std::getenv("OKVIS_NN_WAIT_MS")) {
      try { waitMs = std::max(0, std::stoi(w)); } catch(...) {}
    }
    if (!useDaemon) {
      const char* devEnv = std::getenv("OKVIS_NN_DEVICE");
      std::string devStr = devEnv ? std::string(devEnv) : std::string("cpu");
      std::stringstream cmd;
      cmd << pyCmd
          << " \"" << scriptArg << "\""
          << " --input_bin \"" << inArg << "\""
          << " --fold_root \"" << foldArg << "\""
          << " --output_txt \"" << outArg << "\""
          << " --device " << devStr;
      int ret = std::system(cmd.str().c_str());
      okAll = (ret == 0);
    } else {
      auto t0p = std::chrono::steady_clock::now();
      for (;;) {
        if (boost::filesystem::exists(outTxt)) {
          std::ifstream fcheck(outTxt);
          int kread = -1; fcheck >> kread;
          if (kread == K) { okAll = true; break; }
        }
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t0p).count() > waitMs) {
          okAll = false; break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
  }
  if (!okAll) {
    return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
  }

  std::ifstream fi(outTxt);
  if (!fi.good()) {
    return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
  }
  int Mfile = 0; fi >> Mfile;
  int M = std::min(Mfile, (int)imu.size());
  if (M <= 0) {
    return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
  }

  // Build interval list aligned to [t0,t1] and imu stamps
  std::vector<PerAxisTableSchedule::Interval> intervals;
  intervals.reserve(static_cast<size_t>(M));
  auto toLower = [](std::string s){ std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){return std::tolower(c);}); return s; };
  const std::string outType = toLower(parameters.nn.imuOutputType);
  const bool isVariance = (outType == "variance" || outType == "var" || outType == "e2" || outType == "discrete");
  const double rateHz = parameters.imu.rate > 0 ? (double)parameters.imu.rate : 200.0;
  const double fallbackDt = 1.0 / rateHz;
  const double halfLifeSec = std::max(0.0, parameters.nn.imuEmaHalfLifeMs * 0.001);
  const double ratioLimit = std::max(1.0, parameters.nn.imuRatioLimit);
  const Eigen::Vector3d base_g = Eigen::Vector3d::Constant(parameters.imu.sigma_g_c);
  const Eigen::Vector3d base_a = Eigen::Vector3d::Constant(parameters.imu.sigma_a_c);
  const Eigen::Vector3d min_g = base_g * parameters.nn.imuSigmaMinFactor;
  const Eigen::Vector3d max_g = base_g * parameters.nn.imuSigmaMaxFactor;
  const Eigen::Vector3d min_a = base_a * parameters.nn.imuSigmaMinFactor;
  const Eigen::Vector3d max_a = base_a * parameters.nn.imuSigmaMaxFactor;
  Eigen::Vector3d prev_g = base_g;
  Eigen::Vector3d prev_a = base_a;

  for (int i = 0; i < M; ++i) {
    double x1, x2, x3, y1, y2, y3;
    if (!(fi >> x1 >> x2 >> x3 >> y1 >> y2 >> y3)) { intervals.clear(); break; }
    okvis::Time a0 = (i == 0) ? t0 : imu[static_cast<size_t>(i)].timeStamp;
    okvis::Time a1;
    if (i + 1 < M) { a1 = imu[static_cast<size_t>(i + 1)].timeStamp; } else { a1 = t1; }
    double dt = (a1 - a0).toSec(); if (!(dt > 0.0)) dt = fallbackDt;

    Eigen::Vector3d g_raw(x1, x2, x3);
    Eigen::Vector3d a_raw(y1, y2, y3);
    if (isVariance) {
      g_raw = g_raw.cwiseMax(0.0).cwiseSqrt() / std::sqrt(std::max(dt, 1e-6));
      a_raw = a_raw.cwiseMax(0.0).cwiseSqrt() / std::sqrt(std::max(dt, 1e-6));
    }
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(g_raw[k])) g_raw[k] = (i > 0 ? prev_g[k] : base_g[k]);
      if (!std::isfinite(a_raw[k])) a_raw[k] = (i > 0 ? prev_a[k] : base_a[k]);
    }
    Eigen::Vector3d g_clamped = g_raw.cwiseMax(min_g).cwiseMin(max_g);
    Eigen::Vector3d a_clamped = a_raw.cwiseMax(min_a).cwiseMin(max_a);
    for (int k = 0; k < 3; ++k) {
      const double lo_g = prev_g[k] / ratioLimit, hi_g = prev_g[k] * ratioLimit;
      const double lo_a = prev_a[k] / ratioLimit, hi_a = prev_a[k] * ratioLimit;
      g_clamped[k] = std::min(std::max(g_clamped[k], lo_g), hi_g);
      a_clamped[k] = std::min(std::max(a_clamped[k], lo_a), hi_a);
    }
    double alpha = 1.0;
    if (halfLifeSec > 0.0) {
      alpha = 1.0 - std::pow(0.5, std::max(0.0, dt) / halfLifeSec);
      if (alpha < 0.0) 
        alpha = 0.0;
      if (alpha > 1.0) 
        alpha = 1.0;
    }
    Eigen::Vector3d g_smooth = prev_g + alpha * (g_clamped - prev_g);
    Eigen::Vector3d a_smooth = prev_a + alpha * (a_clamped - prev_a);

    PerAxisTableSchedule::Interval I;
    I.t0 = a0; I.t1 = a1;
    I.sgg = g_smooth;
    I.saa = a_smooth;
    intervals.push_back(I);
    prev_g = g_smooth; prev_a = a_smooth;
  }
  if (intervals.empty()) {
    return std::shared_ptr<okvis::ceres::ImuNoiseSchedule>();
  }
  return std::make_shared<PerAxisTableSchedule>(std::move(intervals));
}

} // anonymous namespace


int main(int argc, char **argv)
{
  google::InitGoogleLogging(argv[0]);
  FLAGS_stderrthreshold = 0;  // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;


  if (argc != 3 && argc != 4) {
    LOG(ERROR)<<
    "Usage: ./" << argv[0] << " configuration-yaml-file dataset-folder [skip-first-seconds]";
    return -1;
  }

  okvis::Duration deltaT(0.0);
  if (argc == 4) {
    deltaT = okvis::Duration(atof(argv[3]));
  }

  // read configuration file
  std::string configFilename(argv[1]);

  okvis::VioParametersReader vio_parameters_reader(configFilename);
  okvis::VioParameters parameters;
  vio_parameters_reader.getParameters(parameters);

  okvis::ThreadedKFVio okvis_estimator(parameters);
  signal(SIGINT, sigint_handler);

  auto vis_cb = [](uint64_t poseId, size_t camIdx, const okvis::MultiFramePtr& mf,
                   std::vector<Eigen::Matrix2d>& sigmas, std::vector<double>& qs) -> bool {
    if (g_stop.load()) return false;
    const size_t n = mf->numKeypoints(camIdx);
    sigmas.clear();
    qs.clear();
    sigmas.reserve(n);
    qs.reserve(n);
    const cv::Mat & img = mf->image(camIdx);
    if (g_stop.load()) return false;
    const int patch = 32;
    const int h = patch / 2;
    const int C = 2;
    if (img.empty() || img.channels() != 1 || n == 0) {
      const double var = 0.25;
      for (size_t k = 0; k < n; ++k) {
        Eigen::Matrix2d S = Eigen::Matrix2d::Zero();
        S(0,0) = var;
        S(1,1) = var;
        sigmas.push_back(S);
        qs.push_back(1.0);
      }
      return true;
    }
    std::vector<unsigned char> buf;
    buf.resize(n * C * patch * patch);
    const int G_raw = 7;
    std::vector<float> geoms;
    geoms.assign(n * G_raw, 0.0f);
    size_t off = 0;
    for (size_t k = 0; k < n; ++k) {
      Eigen::Vector2d px;
      bool ok = mf->getKeypoint(camIdx, k, px);
      int x = ok ? int(std::lround(px[0])) : -100000;
      int y = ok ? int(std::lround(px[1])) : -100000;
      for (int c = 0; c < C; ++c) {
        for (int dy = -h; dy < -h + patch; ++dy) {
          for (int dx = -h; dx < -h + patch; ++dx) {
            unsigned char v = 0;
            int xi = x + dx;
            int yi = y + dy;
            if (xi >= 0 && yi >= 0 && xi < img.cols && yi < img.rows) {
              v = img.at<unsigned char>(yi, xi);
            }
            buf[off++] = v;
          }
        }
      }
      cv::Mat patchMat(patch, patch, CV_8UC1, cv::Scalar(0));
      for (int dy = -h; dy < -h + patch; ++dy) {
        for (int dx = -h; dx < -h + patch; ++dx) {
          unsigned char v = 0;
          int xi = x + dx;
          int yi = y + dy;
          if (xi >= 0 && yi >= 0 && xi < img.cols && yi < img.rows) {
            v = img.at<unsigned char>(yi, xi);
          }
          int ry = dy + h;
          int rx = dx + h;
          patchMat.at<unsigned char>(ry, rx) = v;
        }
      }
      double u1n = 0.0;
      double v1n = 0.0;
      double r1 = 0.0;
      std::shared_ptr<const okvis::cameras::CameraBase> camGeom = mf->geometry(camIdx);
      if (camGeom && ok) {
        Eigen::Vector3d dir;
        if (camGeom->backProject(px, &dir) && std::abs(dir[2]) > 1e-6) {
          u1n = dir[0] / dir[2];
          v1n = dir[1] / dir[2];
          r1 = std::sqrt(u1n * u1n + v1n * v1n);
        }
      }
      cv::Mat gx, gy, mag;
      cv::Sobel(patchMat, gx, CV_32F, 1, 0, 3);
      cv::Sobel(patchMat, gy, CV_32F, 0, 1, 3);
      cv::magnitude(gx, gy, mag);
      double gradMean = cv::mean(gx)[0];
      if (!mag.empty()) {
        gradMean = cv::mean(mag)[0];
      }
      cv::Mat corner;
      cv::cornerMinEigenVal(patchMat, corner, 3, 3);
      double cornerMean = 0.0;
      if (!corner.empty()) {
        cornerMean = cv::mean(corner)[0];
      }
      double lumMean = cv::mean(patchMat)[0];
      float* g = geoms.data() + k * G_raw;
      g[0] = static_cast<float>(u1n);
      g[1] = static_cast<float>(v1n);
      g[2] = static_cast<float>(r1);
      g[3] = static_cast<float>(gradMean);
      g[4] = static_cast<float>(cornerMean);
      g[5] = static_cast<float>(lumMean);
      const float K_tokens = 256.0f;
      g[6] = static_cast<float>(k) / K_tokens;
    }
    if (g_stop.load()) return false;
    boost::filesystem::path base = boost::filesystem::current_path();
    boost::filesystem::path script = base / "../vis_uncertainty/predict_once.py";
    if (!boost::filesystem::exists(script)) script = base / "vis_uncertainty/predict_once.py";
    boost::filesystem::path fold_root = base / "../vis_uncertainty/vis_mh";
    if (!boost::filesystem::exists(fold_root)) fold_root = base / "vis_uncertainty/vis_mh";
    boost::filesystem::path tmpdir = base / "../vis_uncertainty/tmp";
    if (!boost::filesystem::exists(tmpdir)) tmpdir = base / "vis_uncertainty/tmp";
    if (!boost::filesystem::exists(tmpdir)) boost::filesystem::create_directories(tmpdir);
    std::stringstream inBinSs; inBinSs << (tmpdir / (std::to_string(poseId) + "_cam" + std::to_string(camIdx) + ".bin")).string();
    std::stringstream outTxtSs; outTxtSs << (tmpdir / (std::to_string(poseId) + "_cam" + std::to_string(camIdx) + ".txt")).string();
    std::string inBin = inBinSs.str();
    std::string outTxt = outTxtSs.str();
    {
      std::ofstream f(inBin, std::ios::binary);
      int32_t Ki = static_cast<int32_t>(n);
      int32_t Ci = C;
      int32_t Hi = patch;
      int32_t Wi = patch;
      f.write(reinterpret_cast<const char*>(&Ki), sizeof(int32_t));
      f.write(reinterpret_cast<const char*>(&Ci), sizeof(int32_t));
      f.write(reinterpret_cast<const char*>(&Hi), sizeof(int32_t));
      f.write(reinterpret_cast<const char*>(&Wi), sizeof(int32_t));
      f.write(reinterpret_cast<const char*>(buf.data()), buf.size());
      if (!geoms.empty()) {
        f.write(reinterpret_cast<const char*>(geoms.data()), geoms.size() * sizeof(float));
      }
    }
    // Allow overriding python command, e.g. set OKVIS_PYTHON_CMD="wsl python3"
    const char* pyEnv = std::getenv("OKVIS_PYTHON_CMD");
    std::string pyCmd = pyEnv ? std::string(pyEnv) : std::string("python");
    auto toWslPath = [](const std::string& winPath) -> std::string {
      if (winPath.empty()) return winPath;
      // If already looks like a POSIX path, return as-is
      if (winPath[0] == '/' || (winPath.size() > 1 && winPath[0] == '.' && (winPath[1] == '/' || winPath[1] == '\\'))) {
        std::string posix = winPath;
        std::replace(posix.begin(), posix.end(), '\\', '/');
        return posix;
      }
      // Expect form like "X:\\..."
      if (winPath.size() >= 2 && winPath[1] == ':') {
        char dl = (char)std::tolower(winPath[0]);
        std::string rest = winPath.substr(2);
        std::replace(rest.begin(), rest.end(), '\\', '/');
        if (!rest.empty() && (rest[0] == '/' || rest[0] == '\\')) rest = rest.substr(1);
        return std::string("/mnt/") + dl + "/" + rest;
      }
      // Fallback: just replace backslashes
      std::string posix = winPath;
      std::replace(posix.begin(), posix.end(), '\\', '/');
      return posix;
    };
    bool useWsl = (pyCmd.rfind("wsl", 0) == 0);
    auto absScript = boost::filesystem::absolute(script).string();
    auto absFold = boost::filesystem::absolute(fold_root).string();
    auto absInBin = boost::filesystem::absolute(inBin).string();
    auto absOutTxt = boost::filesystem::absolute(outTxt).string();
    std::string scriptArg = useWsl ? toWslPath(absScript) : absScript;
    std::string foldArg = useWsl ? toWslPath(absFold) : absFold;
    std::string inArg = useWsl ? toWslPath(absInBin) : absInBin;
    std::string outArg = useWsl ? toWslPath(absOutTxt) : absOutTxt;
    std::string calibArg = useWsl ? toWslPath((fold_root / "calibrator_oof.json").string())
                                  : (fold_root / "calibrator_oof.json").string();
    std::string statsArg = useWsl ? toWslPath((fold_root / "geom_stats_24d.npz").string())
                                  : (fold_root / "geom_stats_24d.npz").string();
    // If daemon mode enabled, skip spawning python and wait for server to produce output
    bool useDaemon = false;
    if (const char* d = std::getenv("OKVIS_NN_DAEMON")) {
      std::string ds(d);
      useDaemon = (ds == "1" || ds == "true" || ds == "TRUE");
    }
    int waitMs = 1500; // default 1.5s
    if (const char* w = std::getenv("OKVIS_NN_WAIT_MS")) {
      try { waitMs = std::max(0, std::stoi(w)); } catch(...) {}
    }
    bool okAll = false;
    if (!useDaemon) {
      const char* devEnv = std::getenv("OKVIS_NN_DEVICE");
      std::string devArg = devEnv ? std::string(devEnv) : std::string("cpu");
      std::stringstream cmd;
      cmd << pyCmd
          << " \"" << scriptArg << "\""
          << " --input_bin \"" << inArg << "\""
          << " --fold_root \"" << foldArg << "\""
          << " --calibrator_json \"" << calibArg << "\""
          << " --geom_stats \"" << statsArg << "\""
          << " --output_txt \"" << outArg << "\""
          << " --device " << devArg;
      if (g_stop.load()) return false;
      int ret = std::system(cmd.str().c_str());
      okAll = (ret == 0);
    } else {
      // Poll for output written by persistent server
      auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        if (g_stop.load()) return false;
        if (boost::filesystem::exists(outTxt)) {
          // quick sanity: ensure first line equals K
          std::ifstream fi(outTxt);
          int kread = -1; fi >> kread;
          if (kread == int(n)) { okAll = true; break; }
        }
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count() > waitMs) {
          okAll = false; break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
    std::vector<double> vx(n, 0.25), vy(n, 0.25), qv(n, 1.0);
    if (okAll) {
      std::ifstream fi(outTxt);
      if (!fi.good()) okAll = false;
      int kread = 0;
      if (okAll) {
        fi >> kread;
        if (kread != int(n)) okAll = false;
        for (size_t i = 0; okAll && i < n; ++i) {
          double a, b, c;
          if (!(fi >> a >> b >> c)) { okAll = false; break; }
          vx[i] = a; vy[i] = b; qv[i] = c;
        }
      }
    }

    LOG(INFO) << "VIS NN inference pose=" << poseId
              << " cam=" << camIdx
              << " n=" << n
              << " useDaemon=" << (useDaemon ? 1 : 0)
              << " waitMs=" << waitMs
              << " okAll=" << okAll;

    const double fallbackVar = 0.25;
    for (size_t k = 0; k < n; ++k) {
      Eigen::Matrix2d S = Eigen::Matrix2d::Zero();
      if (okAll) {
        S(0,0) = vx[k];
        S(1,1) = vy[k];
        sigmas.push_back(S);
        qs.push_back(qv[k]);
      } else {
        S(0,0) = fallbackVar;
        S(1,1) = fallbackVar;
        sigmas.push_back(S);
        qs.push_back(1.0);
      }
    }
    return true;
  };
  auto imu_factory = [&parameters](const okvis::ImuMeasurementDeque& imu, const okvis::Time& t0, const okvis::Time& t1) -> std::shared_ptr<okvis::ceres::ImuNoiseSchedule> {
    auto sched = BuildImuScheduleFromPython(imu, t0, t1, parameters);
    if (sched) return sched;
    return std::make_shared<NullSchedule>();
  };
  if (parameters.nn.enableVisNN) {
    okvis_estimator.setVisInferenceCallback(vis_cb);
    LOG(INFO) << "VIS neural network is ENABLED via config(nn.enableVisNN).";
  } else {
    LOG(INFO) << "VIS neural network is DISABLED via config(nn.enableVisNN).";
  }
  if (parameters.nn.enableImuNN) {
    okvis_estimator.setImuNoiseScheduleFactory(imu_factory);
    LOG(INFO) << "IMU neural network is ENABLED via config(nn.enableImuNN).";
  } else {
    LOG(INFO) << "IMU neural network is DISABLED via config(nn.enableImuNN).";
  }

  std::unique_ptr<PoseViewer> poseViewer;
  if (parameters.visualization.displayImages) {
    poseViewer.reset(new PoseViewer());
  }

  auto trajFile = std::make_shared<std::ofstream>("trajectory_tum.txt", std::ios::out);
  okvis_estimator.setFullStateCallback(
      [&poseViewer, trajFile](const okvis::Time & t,
                              const okvis::kinematics::Transformation & T_WS,
                              const Eigen::Matrix<double, 9, 1> & speedAndBiases,
                              const Eigen::Matrix<double, 3, 1> & omega_S) {
        if (poseViewer) {
          poseViewer->publishFullStateAsCallback(t, T_WS, speedAndBiases, omega_S);
        }
        if (trajFile && trajFile->good()) {
          Eigen::Quaterniond q(T_WS.C());
          Eigen::Vector3d p = T_WS.r();
          (*trajFile) << std::fixed << std::setprecision(9) << t.toSec() << " "
                      << std::setprecision(6)
                      << p[0] << " " << p[1] << " " << p[2] << " "
                      << q.x() << " " << q.y() << " " << q.z() << " " << q.w()
                      << std::endl;
        }
      });

  okvis_estimator.setBlocking(true);

  // the folder path
  std::string path(argv[2]);

  const unsigned int numCameras = parameters.nCameraSystem.numCameras();

  // open the IMU file
  std::string line;
  std::ifstream imu_file(path + "/imu0/data.csv");
  if (!imu_file.good()) {
    LOG(ERROR)<< "no imu file found at " << path+"/imu0/data.csv";
    return -1;
  }
  int number_of_lines = 0;
  while (std::getline(imu_file, line))
    ++number_of_lines;
  LOG(INFO)<< "No. IMU measurements: " << number_of_lines-1;
  if (number_of_lines - 1 <= 0) {
    LOG(ERROR)<< "no imu messages present in " << path+"/imu0/data.csv";
    return -1;
  }
  // set reading position to second line
  imu_file.clear();
  imu_file.seekg(0, std::ios::beg);
  std::getline(imu_file, line);

  std::vector<okvis::Time> times;
  okvis::Time latest(0);
  int num_camera_images = 0;
  std::vector < std::vector < std::string >> image_names(numCameras);
  for (size_t i = 0; i < numCameras; ++i) {
    num_camera_images = 0;
    std::string folder(path + "/cam" + std::to_string(i) + "/data");

    for (auto it = boost::filesystem::directory_iterator(folder);
        it != boost::filesystem::directory_iterator(); it++) {
      if (!boost::filesystem::is_directory(it->path())) {  //we eliminate directories
        num_camera_images++;
        image_names.at(i).push_back(it->path().filename().string());
      } else {
        continue;
      }
    }

    if (num_camera_images == 0) {
      LOG(ERROR)<< "no images at " << folder;
      return 1;
    }

    LOG(INFO)<< "No. cam " << i << " images: " << num_camera_images;
    // the filenames are not going to be sorted. So do this here
    std::sort(image_names.at(i).begin(), image_names.at(i).end());
  }

  std::vector < std::vector < std::string > ::iterator
      > cam_iterators(numCameras);
  for (size_t i = 0; i < numCameras; ++i) {
    cam_iterators.at(i) = image_names.at(i).begin();
  }

  int counter = 0;
  okvis::Time start(0.0);
  while (!g_stop.load()) {
    okvis_estimator.display();
    if (poseViewer) {
      poseViewer->display();
    }

    // check if at the end
    for (size_t i = 0; i < numCameras; ++i) {
      if (cam_iterators[i] == image_names[i].end()) {
        std::cout << std::endl << "Finished. Press any key to exit." << std::endl << std::flush;
        if (parameters.visualization.displayImages) {
          cv::waitKey();
        }
        return 0;
      }
    }

    /// add images
    okvis::Time t;

    for (size_t i = 0; i < numCameras; ++i) {
      cv::Mat filtered = cv::imread(
          path + "/cam" + std::to_string(i) + "/data/" + *cam_iterators.at(i),
          cv::IMREAD_GRAYSCALE);
      std::string nanoseconds = cam_iterators.at(i)->substr(
          cam_iterators.at(i)->size() - 13, 9);
      std::string seconds = cam_iterators.at(i)->substr(
          0, cam_iterators.at(i)->size() - 13);
      t = okvis::Time(std::stoi(seconds), std::stoi(nanoseconds));
      if (start == okvis::Time(0.0)) {
        start = t;
      }

      // get all IMU measurements till then
      okvis::Time t_imu = start;
      do {
        if (!std::getline(imu_file, line)) {
          std::cout << std::endl << "Finished. Press any key to exit." << std::endl << std::flush;
          if (parameters.visualization.displayImages) {
            cv::waitKey();
          }
          return 0;
        }

        std::stringstream stream(line);
        std::string s;
        std::getline(stream, s, ',');
        std::string nanoseconds = s.substr(s.size() - 9, 9);
        std::string seconds = s.substr(0, s.size() - 9);

        Eigen::Vector3d gyr;
        for (int j = 0; j < 3; ++j) {
          std::getline(stream, s, ',');
          gyr[j] = std::stof(s);
        }

        Eigen::Vector3d acc;
        for (int j = 0; j < 3; ++j) {
          std::getline(stream, s, ',');
          acc[j] = std::stof(s);
        }

        t_imu = okvis::Time(std::stoi(seconds), std::stoi(nanoseconds));

        // add the IMU measurement for (blocking) processing
        if (g_stop.load()) return 0;
        if (t_imu - start + okvis::Duration(1.0) > deltaT) {
          okvis_estimator.addImuMeasurement(t_imu, acc, gyr);
        }

      } while (t_imu <= t);

      // add the image to the frontend for (blocking) processing
      if (g_stop.load()) return 0;
      if (t - start > deltaT) {
        okvis_estimator.addImage(t, i, filtered);
      }

      cam_iterators[i]++;
    }
    ++counter;

    // display progress
    if (counter % 20 == 0) {
      std::cout << "\rProgress: "
          << int(double(counter) / double(num_camera_images) * 100) << "%  "
          << std::flush;
    }

  }

  std::cout << std::endl << std::flush;
  return 0;
}
