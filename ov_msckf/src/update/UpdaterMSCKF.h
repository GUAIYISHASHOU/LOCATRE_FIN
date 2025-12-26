/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef OV_MSCKF_UPDATER_MSCKF_H
#define OV_MSCKF_UPDATER_MSCKF_H

#include <Eigen/Eigen>
#include <memory>

#include "feat/FeatureInitializerOptions.h"

#include "UpdaterOptions.h"

namespace ov_core {
class Feature;
class FeatureInitializer;
} // namespace ov_core

namespace ov_msckf {

class State;

/**
 * @brief Will compute the system for our sparse features and update the filter.
 *
 * This class is responsible for computing the entire linear system for all features that are going to be used in an update.
 * This follows the original MSCKF, where we first triangulate features, we then nullspace project the feature Jacobian.
 * After this we compress all the measurements to have an efficient update and update the state.
 */
class UpdaterMSCKF {

public:
  /**
   * @brief Default constructor for our MSCKF updater
   *
   * Our updater has a feature initializer which we use to initialize features as needed.
   * Also the options allow for one to tune the different parameters for update.
   *
   * @param options Updater options (include measurement noise value)
   * @param feat_init_options Feature initializer options
   */
  UpdaterMSCKF(UpdaterOptions &options, ov_core::FeatureInitializerOptions &feat_init_options);

  /**
   * @brief Given tracked features, this will try to use them to update the state.
   *
   * @param state State of the filter
   * @param feature_vec Features that can be used for update
   */
  void update(std::shared_ptr<State> state, std::vector<std::shared_ptr<ov_core::Feature>> &feature_vec);

  /// Set a dynamic pixel noise (standard deviation in pixels) for the next update only
  void set_dynamic_sigma_pix(double sigma_pix_dyn) {
    if (sigma_pix_dyn > 0.0) {
      sigma_pix_sq_dyn = sigma_pix_dyn * sigma_pix_dyn;
      use_sigma_pix_sq_dyn = true;
    }
  }

  /// Clear any dynamic pixel noise and revert to the default from _options
  void clear_dynamic_sigma_pix() { use_sigma_pix_sq_dyn = false; }

  void set_visnn_q(double q);

  void clear_visnn_q() {
    visnn_q_active = false;
    visnn_q_current = 1.0;
    visnn_w_q_current = 1.0;
  }

protected:
  /// Options used during update
  UpdaterOptions _options;

  /// If true, use sigma_pix_sq_dyn instead of _options.sigma_pix_sq
  bool use_sigma_pix_sq_dyn = false;

  /// Dynamic pixel noise variance used when use_sigma_pix_sq_dyn is true
  double sigma_pix_sq_dyn = 0.0;

  bool visnn_use_q_weighting = false;

  double visnn_q_drop_th = 0.20;

  double visnn_q_weight_min = 0.50;

  bool visnn_q_active = false;

  double visnn_q_current = 1.0;

  double visnn_w_q_current = 1.0;

  /// Feature initializer class object
  std::shared_ptr<ov_core::FeatureInitializer> initializer_feat;

  /// Chi squared 95th percentile table (lookup would be size of residual)
  std::map<int, double> chi_squared_table;
};

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATER_MSCKF_H
