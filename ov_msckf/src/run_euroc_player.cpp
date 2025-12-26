#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "utils/dataset_reader.h"
#include "utils/print.h"
#include "utils/sensor_data.h"

using namespace ov_msckf;

int main(int argc, char **argv) {

  std::string config_path = "unset_path_to_config.yaml";
  if (argc > 1) {
    config_path = argv[1];
  }

  auto parser = std::make_shared<ov_core::YamlParser>(config_path);

  std::string verbosity = "INFO";
  parser->parse_config("verbosity", verbosity);
  ov_core::Printer::setPrintLevel(verbosity);

  bool save_total_state = false;
  std::string filepath_est;
  parser->parse_config("save_total_state", save_total_state);
  parser->parse_config("filepath_est", filepath_est);

  std::ofstream csv_file;
  if (save_total_state && !filepath_est.empty()) {
    csv_file.open(filepath_est.c_str());
    if (!csv_file.is_open()) {
      PRINT_ERROR("unable to open CSV output file!\n");
    } else {
      csv_file << "t,px,py,pz,qw,qx,qy,qz" << std::endl;
    }
  }

  VioManagerOptions params;
  params.print_and_load(parser);
  params.num_opencv_threads = 0;
  params.use_multi_threading_pubs = false;
  params.use_multi_threading_subs = false;

  std::string euroc_root = "/mnt/f/SLAMdata/EuRoC/MH_01_easy/mav0";
  parser->parse_external("relative_config_imu", "imu0", "dataset_path", euroc_root);

  std::string imu_csv = euroc_root + "/imu0/data.csv";
  std::string cam0_csv = euroc_root + "/cam0/data.csv";
  std::string cam1_csv = euroc_root + "/cam1/data.csv";

  std::ifstream imu_file(imu_csv);
  std::ifstream cam0_file(cam0_csv);
  std::ifstream cam1_file(cam1_csv);
  if (!imu_file.is_open() || !cam0_file.is_open() || !cam1_file.is_open()) {
    PRINT_ERROR("ERROR: unable to open EuRoC CSV files.\n");
    return EXIT_FAILURE;
  }

  std::string line;
  std::getline(imu_file, line);
  std::getline(cam0_file, line);
  std::getline(cam1_file, line);

  auto trim_str = [](std::string &s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
      s.pop_back();
    }
  };

  std::vector<ov_core::ImuData> imu_data;
  while (std::getline(imu_file, line)) {
    if (line.empty())
      continue;
    std::stringstream ss(line);
    std::string field;
    std::vector<std::string> fields;
    while (std::getline(ss, field, ',')) {
      fields.push_back(field);
    }
    if (fields.size() < 7)
      continue;
    ov_core::ImuData m;
    double t_ns = std::atof(fields[0].c_str());
    m.timestamp = 1e-9 * t_ns;
    m.wm << std::atof(fields[1].c_str()), std::atof(fields[2].c_str()), std::atof(fields[3].c_str());
    m.am << std::atof(fields[4].c_str()), std::atof(fields[5].c_str()), std::atof(fields[6].c_str());
    imu_data.push_back(m);
  }

  std::vector<std::pair<double, std::string>> cam0_data;
  while (std::getline(cam0_file, line)) {
    if (line.empty())
      continue;
    std::stringstream ss(line);
    std::string t_str, path_str;
    if (!std::getline(ss, t_str, ','))
      continue;
    if (!std::getline(ss, path_str, ','))
      continue;
    trim_str(path_str);
    double t_ns = std::atof(t_str.c_str());
    double t = 1e-9 * t_ns;
    cam0_data.emplace_back(t, euroc_root + "/cam0/data/" + path_str);
  }

  std::vector<std::pair<double, std::string>> cam1_data;
  while (std::getline(cam1_file, line)) {
    if (line.empty())
      continue;
    std::stringstream ss(line);
    std::string t_str, path_str;
    if (!std::getline(ss, t_str, ','))
      continue;
    if (!std::getline(ss, path_str, ','))
      continue;
    double t_ns = std::atof(t_str.c_str());
    double t = 1e-9 * t_ns;
    cam1_data.emplace_back(t, euroc_root + "/cam1/data/" + path_str);
  }

  imu_file.close();
  cam0_file.close();
  cam1_file.close();

  if (imu_data.empty() || cam0_data.empty()) {
    PRINT_ERROR("ERROR: empty EuRoC data.\n");
    return EXIT_FAILURE;
  }

  auto sys = std::make_shared<VioManager>(params);

  size_t imu_idx = 0;
  size_t cam0_idx = 0;
  size_t cam1_idx = 0;

  while (cam0_idx < cam0_data.size()) {

    double t_cam = cam0_data[cam0_idx].first;

    while (imu_idx < imu_data.size() && imu_data[imu_idx].timestamp <= t_cam) {
      sys->feed_measurement_imu(imu_data[imu_idx]);
      imu_idx++;
    }

    ov_core::CameraData cd;
    cd.timestamp = t_cam;

    cv::Mat img0 = cv::imread(cam0_data[cam0_idx].second, cv::IMREAD_GRAYSCALE);
    if (img0.empty()) {
      PRINT_WARNING("WARNING: failed to read cam0 image %s.\n", cam0_data[cam0_idx].second.c_str());
      cam0_idx++;
      continue;
    }
    cd.sensor_ids.push_back(0);
    cd.images.push_back(img0);
    cd.masks.push_back(cv::Mat::zeros(img0.size(), CV_8UC1));

    if (cam1_idx < cam1_data.size()) {
      double t1 = cam1_data[cam1_idx].first;
      if (std::abs(t1 - t_cam) < 0.02) {
        cv::Mat img1 = cv::imread(cam1_data[cam1_idx].second, cv::IMREAD_GRAYSCALE);
        if (!img1.empty()) {
          cd.sensor_ids.push_back(1);
          cd.images.push_back(img1);
          cd.masks.push_back(cv::Mat::zeros(img1.size(), CV_8UC1));
        }
        cam1_idx++;
      }
    }

    sys->feed_measurement_camera(cd);

    if (save_total_state && csv_file.is_open()) {
      auto current_state = sys->get_state();
      if (current_state != nullptr && current_state->_imu != nullptr) {
        std::lock_guard<std::mutex> lock(current_state->_mutex_state);
        double t_I = current_state->_timestamp;
        if (current_state->_calib_dt_CAMtoIMU != nullptr) {
          t_I += current_state->_calib_dt_CAMtoIMU->value()(0);
        }
        auto q = current_state->_imu->quat();
        auto p = current_state->_imu->pos();
        csv_file << std::setprecision(9) << std::fixed << t_I << "," << p(0) << "," << p(1) << "," << p(2) << "," << q(3)
                 << "," << q(0) << "," << q(1) << "," << q(2) << std::endl;
      }
    }

    cam0_idx++;
  }

  return EXIT_SUCCESS;
}
