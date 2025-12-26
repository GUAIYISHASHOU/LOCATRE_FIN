# OKVIS IMU 神经网络不确定性数据流详解

> 基于当前 `okvis-master` 仓库中的实现（特别是 `okvis_app_synchronous.cpp`、`imu_uncertainty/`、`okvis_ceres`、`okvis_multisensor_processing` 和 `config/*.yaml`）。

---

## 1. 总体目标与大图

### 1.1 这个 IMU NN 在做什么？

传统 OKVIS 中，IMU 噪声是**常数**：

- `imu_params.sigma_g_c`：陀螺连续时间噪声密度 `[rad/s/sqrt(Hz)]`
- `imu_params.sigma_a_c`：加计连续时间噪声密度 `[m/s^2/sqrt(Hz)]`

在 Ceres 里，IMU 预积分误差项 `ImuError` 使用这些常数噪声，形成**固定权重**的残差。

现在的 IMU NN 模块要做的是：

1. 对一段 IMU 序列（加速度 + 角速度）提取时域+频域特征；
2. 用 PyTorch 模型预测每一时刻、每个轴向的**噪声方差/密度**；
3. 在 C++ 端把这些预测值转成随时间变化的 `sigma_g_c(t)`, `sigma_a_c(t)`；
4. 在 Ceres 的 IMU 误差项中按时间段查询这些噪声，动态调整协方差，从而实现**时变权重的 IMU 因子**。

简单图示：

```text
EuRoC imu0/data.csv
   ↓  (读入 + 排队)
ThreadedKFVio::imuMeasurements_  (全局 IMU 队列)
   ↓  (按时间窗口裁剪)
imuData (ImuMeasurementDeque)
   ↓                         ┌────────────────────────────┐
Estimator::buildAndSetImuSchedule()  ──►  BuildImuScheduleFromPython()
                                     │  - 写 .bin 到 imu_uncertainty/tmp
                                     │  - 调 Python / 等待 daemon
                                     │  - 读 .txt + 后处理
                                     └────────────────────────────┘
   ↓
ImuNoiseSchedule (PerAxisTableSchedule: 若干 [t0,t1, sgg, saa] 区间)
   ↓ (挂到 ImuError::schedule_ 上)
Ceres 中的 IMU 残差 ImuError
   - redoPreintegration() 内部按子时间段查询 schedule
   - 更新 P_delta_、information_、squareRootInformation_
```

### 1.2 关键组件一览

- **前端/线程框架**：`okvis_multisensor_processing`
  - `ThreadedKFVio`：管理 IMU 队列、相机队列、匹配、优化等
- **后端（Ceres）**：`okvis_ceres`
  - `ImuError`：IMU 预积分因子，内部支持 `ImuNoiseSchedule`
  - `ImuNoiseSchedule`：接口类，描述任意时间段的噪声
  - `Estimator`：构建因子图，把 schedule 挂到 `ImuError`
- **应用入口**：`okvis_apps/src/okvis_app_synchronous.cpp`
  - 负责：加载 YAML 配置、创建 `ThreadedKFVio`，并注册 IMU NN 的工厂函数
- **IMU NN Python 侧**：`imu_uncertainty/`
  - `predict_once.py`：命令行单次推理脚本（C++ 直接调用）
  - `imu_mh/predict_once_impl.py`：真正的 PyTorch 模型和特征工程
  - `serve_imu_daemon.py`：常驻守护进程模式，避免每次 spawn Python
- **配置读取**：`okvis_common`
  - `Parameters.hpp`：`VioParameters.nn` 的默认值
  - `VioParametersReader.cpp`：从 YAML 读取 `nn.*` 开关与参数

---

## 2. 从 IMU CSV 到 Ceres 因子：完整数据流

### 2.1 数据读入与队列

离线程序入口：`okvis_app_synchronous.cpp`：

- 从命令行接收：
  - `argv[1]`：配置 YAML
  - `argv[2]`：数据集路径（例如 `.../MH_03_medium/mav0`）
- 创建：
  - `okvis::VioParametersReader` → 读取 YAML
  - `okvis::ThreadedKFVio okvis_estimator(parameters);`

IMU 数据读取（简化）：

```cpp
std::ifstream imu_file(path + "/imu0/data.csv");
// 遍历 CSV，每一行解析成 okvis::ImuMeasurement
// 调用 ThreadedKFVio::addImuMeasurement(stamp, acc, gyro)
```

在 `ThreadedKFVio` 内部：

```cpp
bool ThreadedKFVio::addImuMeasurement(const okvis::Time & stamp,
                                      const Eigen::Vector3d & alpha,
                                      const Eigen::Vector3d & omega) {
  okvis::ImuMeasurement imu_measurement;
  imu_measurement.measurement.accelerometers = alpha;
  imu_measurement.measurement.gyroscopes = omega;
  imu_measurement.timeStamp = stamp;
  imuMeasurementsReceived_.Push...(imu_measurement);
}
```

IMU 消费线程 `imuConsumerLoop()`：

1. 从 `imuMeasurementsReceived_` 取出数据
2. 推入全局队列 `imuMeasurements_`
3. 调 `imuFrameSynchronizer_.gotImuData(stamp)` 通知其他线程
4. （可选）根据配置做**IMU 传播用于发布**，与 NN 无关

### 2.2 与图像对齐，构造用于因子的 IMU 段

当有新帧要加入图优化时，`ThreadedKFVio::matchingLoop()` 中会：

1. 计算该帧需要的 IMU 时间窗口：

   ```cpp
   okvis::Time imuDataEndTime = frame->timestamp() + temporal_imu_data_overlap;
   okvis::Time imuDataBeginTime = lastAddedStateTimestamp_ - temporal_imu_data_overlap;
   ```

2. 等待 IMU 数据足够：

   ```cpp
   imuFrameSynchronizer_.waitForUpToDateImuData(imuDataEndTime);
   ```

3. 裁剪出这一段 IMU：

   ```cpp
   okvis::ImuMeasurementDeque imuData = getImuMeasurments(imuDataBeginTime, imuDataEndTime);
   ```

4. **关键一步：构建并设置 IMU 噪声 schedule**：

   ```cpp
   estimator_.buildAndSetImuSchedule(imuData, imuDataBeginTime, imuDataEndTime);
   ```

5. 再调用后端 `estimator_.addStates(frame, imuData, asKeyframe)`，为这个 frame 加入 IMU 因子等。

### 2.3 Estimator 如何使用 schedule 进入 ImuError

在 `Estimator.hpp`：

```cpp
std::shared_ptr<okvis::ceres::ImuNoiseSchedule> imuNoiseSchedule_;

void setImuNoiseSchedule(std::shared_ptr<okvis::ceres::ImuNoiseSchedule> schedule) {
  imuNoiseSchedule_ = schedule;
}

bool buildAndSetImuSchedule(const okvis::ImuMeasurementDeque& imu,
                            const okvis::Time& t0,
                            const okvis::Time& t1) {
  if (!imuScheduleFactory_) return false;
  auto s = imuScheduleFactory_(imu, t0, t1);
  if (s) setImuNoiseSchedule(s);
  return (bool)s;
}
```

在 `Estimator::addStates(...)` 中，创建 IMU 因子时：

```cpp
std::shared_ptr<ceres::ImuError> imuError(
    new ceres::ImuError(imuMeasurements, imuParametersVec_.at(i),
                        lastElementIterator->second.timestamp,
                        states.timestamp));
if (imuNoiseSchedule_) {
  imuError->setNoiseSchedule(imuNoiseSchedule_);
}
```

于是，每个 `ImuError` 内部都持有了一个 `schedule_` 指针，用于控制噪声。

### 2.4 ImuError 里 schedule 的具体作用

核心逻辑在 `ImuError::redoPreintegration(...)` 中（用于构建信息矩阵 `information_` 与其平方根）：

```cpp
// 传统常数噪声：
double sigma_g_c = imuParameters_.sigma_g_c;
double sigma_a_c = imuParameters_.sigma_a_c;
...
Eigen::Vector3d sigma_g_vec = Eigen::Vector3d::Constant(sigma_g_c);
Eigen::Vector3d sigma_a_vec = Eigen::Vector3d::Constant(sigma_a_c);

if (schedule_) {
  Eigen::Vector3d sgg, saa, ag = Eigen::Vector3d::Ones(), aa = Eigen::Vector3d::Ones();
  if (schedule_->query(time, nexttime, &sgg, &saa, &ag, &aa)) {
    // 若 schedule 返回了绝对密度，则直接替换
    sigma_g_vec = sgg;
    sigma_a_vec = saa;
  } else {
    // 否则，把 ag/aa 当作缩放因子乘在默认噪声上
    sigma_g_vec = sigma_g_vec.cwiseProduct(ag);
    sigma_a_vec = sigma_a_vec.cwiseProduct(aa);
  }
}

// 将 per-axis 噪声写入协方差增量：
const Eigen::Vector3d Qg = dt * sigma_g_vec.array().square().matrix();
P_delta_(3,3)...(5,5) += Qg[axis];
const Eigen::Vector3d Qa = dt * sigma_a_vec.array().square().matrix();
P_delta_(6,6)...(8,8) += Qa[axis];
const Eigen::Vector3d Qp = 0.5 * dt * dt * Qa;
P_delta_(0,0)...(2,2) += Qp[axis];
...
```

最后对 `P_delta_` 求逆 → 得到 `information_` 和 `squareRootInformation_`，直接影响 Ceres 残差权重。

> **注意**：`ImuError::propagation(...)`（静态函数，用于前端传播）并不使用 schedule，只用常数噪声；schedule 只影响**优化中的权重**，不会改变纯 IMU 传播的轨迹估计过程。

---

## 3. C++ 端：从 IMU 段到 Python NN 输出的 schedule

### 3.1 工厂函数：BuildImuScheduleFromPython

位置：`okvis_apps/src/okvis_app_synchronous.cpp`，匿名 namespace 内：

```cpp
static std::shared_ptr<okvis::ceres::ImuNoiseSchedule> BuildImuScheduleFromPython(
    const okvis::ImuMeasurementDeque& imu,
    const okvis::Time& t0,
    const okvis::Time& t1,
    const okvis::VioParameters& parameters)
```

调用路径：

```cpp
auto imu_factory = [&parameters](const okvis::ImuMeasurementDeque& imu,
                                 const okvis::Time& t0, const okvis::Time& t1)
    -> std::shared_ptr<okvis::ceres::ImuNoiseSchedule> {
  auto sched = BuildImuScheduleFromPython(imu, t0, t1, parameters);
  if (sched) return sched;
  return std::make_shared<NullSchedule>();
};

if (parameters.nn.enableImuNN) {
  okvis_estimator.setImuNoiseScheduleFactory(imu_factory);
}
```

#### 3.1.1 查找脚本与目录结构

```cpp
namespace fs = boost::filesystem;
fs::path base   = fs::current_path();
fs::path script = base / "../imu_uncertainty/predict_once.py";
if (!fs::exists(script)) script = base / "imu_uncertainty/predict_once.py";

fs::path fold_root = base / "../imu_uncertainty/imu_mh";
if (!fs::exists(fold_root)) fold_root = base / "imu_uncertainty/imu_mh";

fs::path tmpdir = base / "../imu_uncertainty/tmp";
if (!fs::exists(tmpdir)) tmpdir = base / "imu_uncertainty/tmp";
if (!fs::exists(tmpdir)) fs::create_directories(tmpdir);
```

- `predict_once.py`：单次推理脚本
- `imu_mh/`：默认 IMU NN 模型与实现所在目录
- `tmp/`：与 Python 交互所用的 `.bin` / `.txt` 临时文件目录

也支持用环境变量覆盖模型根目录：

```cpp
const char* imuFoldEnv = std::getenv("OKVIS_IMU_FOLD_ROOT");
std::string absFold = (imuFoldEnv && imuFoldEnv[0]) ? std::string(imuFoldEnv)
                                                    : fs::absolute(fold_root).string();
```

#### 3.1.2 写入输入二进制 `.bin`

对于这次调用窗口内的 `imu` 队列：

```cpp
const int K = static_cast<int>(imu.size());
std::vector<int64_t> tns(K);
std::vector<double> gx, gy, gz, ax, ay, az;
...
for i in [0..K-1]:
  tns[i] = sec * 1e9 + nsec;
  gx[i], gy[i], gz[i] = m.measurement.gyroscopes;
  ax[i], ay[i], az[i] = m.measurement.accelerometers;

// 写文件格式：
// [int32 K]
// [int64 t_ns * K]
// [double gx * K]
// [double gy * K]
// [double gz * K]
// [double ax * K]
// [double ay * K]
// [double az * K]
```

文件名约定：

```cpp
inBin = tmpdir / ("{t0.sec}_{t0.nsec}.bin");
outTxt = tmpdir / ("{t0.sec}_{t0.nsec}.txt");
```

#### 3.1.3 调用 Python：单次模式 vs 守护进程模式

1. **Python 命令**：

   ```cpp
   const char* pyEnv = std::getenv("OKVIS_PYTHON_CMD");
   std::string pyCmd = pyEnv ? std::string(pyEnv) : std::string("python");
   ```

   - 常用：
     - Windows 直接：`OKVIS_PYTHON_CMD=python`
     - WSL GPU：`OKVIS_PYTHON_CMD="wsl python3"`

2. 路径在 Windows/WSL 下自动转换：

   ```cpp
   std::string scriptArg = toWslPathIfNeeded(pyCmd, absScript);
   std::string foldArg   = toWslPathIfNeeded(pyCmd, absFold);
   std::string inArg     = toWslPathIfNeeded(pyCmd, absInBin);
   std::string outArg    = toWslPathIfNeeded(pyCmd, absOutTxt);
   ```

3. **守护进程开关**：

   ```cpp
   bool useDaemon = false;
   if (const char* d = std::getenv("OKVIS_NN_DAEMON")) {
     std::string ds(d);
     useDaemon = (ds == "1" || ds == "true" || ds == "TRUE");
   }

   int waitMs = 1500; // 默认等待 1.5s
   if (const char* w = std::getenv("OKVIS_NN_WAIT_MS")) {
     waitMs = std::max(0, std::stoi(w));
   }
   ```

4. **非守护进程（默认）**：直接 spawn Python 一次

   ```cpp
   const char* devEnv = std::getenv("OKVIS_NN_DEVICE");
   std::string devStr = devEnv ? std::string(devEnv) : std::string("cpu");

   cmd << pyCmd
       << " \"" << scriptArg << "\""
       << " --input_bin \"" << inArg << "\""
       << " --fold_root \"" << foldArg << "\""
       << " --output_txt \"" << outArg << "\""
       << " --device " << devStr;

   int ret = std::system(cmd.str().c_str());
   okAll = (ret == 0);
   ```

5. **守护进程模式**：

   - C++ 不再启动 Python，而是假设你在外面先启动了：

     ```bash
     # 例：在 WSL 里
     python imu_uncertainty/serve_imu_daemon.py \
       --tmp_dir /mnt/f/LOCATE/okvis-master/imu_uncertainty/tmp \
       --fold_root /mnt/f/LOCATE/okvis-master/imu_uncertainty/imu_mh \
       --device cuda:0 --sleep_ms 50 --verbose
     ```

   - C++ 只是在 `waitMs` 时间内轮询 `outTxt` 是否存在并且首行 `K` 正确。

#### 3.1.4 从 `.txt` 构造 PerAxisTableSchedule

Python 成功后，`outTxt` 内容类似：

```text
K
sgx_0 sgy_0 sgz_0 sax_0 say_0 saz_0
...
sgx_{K-1} ... saz_{K-1}
```

C++ 端读取：

```cpp
int Mfile = 0; fi >> Mfile;
int M = std::min(Mfile, (int)imu.size());
...
for i in [0..M-1]:
  double x1,x2,x3,y1,y2,y3;
  fi >> x1 >> x2 >> x3 >> y1 >> y2 >> y3;
```

然后根据 YAML 中 `nn.*` 参数进行一系列变换：

```cpp
auto toLower = ...;
const std::string outType = toLower(parameters.nn.imuOutputType);
const bool isVariance = (outType == "variance" || outType == "var" || outType == "e2" || outType == "discrete");

const double rateHz   = parameters.imu.rate > 0 ? (double)parameters.imu.rate : 200.0;
const double fallbackDt = 1.0 / rateHz;
const double halfLifeSec = std::max(0.0, parameters.nn.imuEmaHalfLifeMs * 0.001);
const double ratioLimit  = std::max(1.0, parameters.nn.imuRatioLimit);

const Eigen::Vector3d base_g = Eigen::Vector3d::Constant(parameters.imu.sigma_g_c);
const Eigen::Vector3d base_a = Eigen::Vector3d::Constant(parameters.imu.sigma_a_c);
const Eigen::Vector3d min_g  = base_g * parameters.nn.imuSigmaMinFactor;
const Eigen::Vector3d max_g  = base_g * parameters.nn.imuSigmaMaxFactor;
const Eigen::Vector3d min_a  = base_a * parameters.nn.imuSigmaMinFactor;
const Eigen::Vector3d max_a  = base_a * parameters.nn.imuSigmaMaxFactor;
Eigen::Vector3d prev_g = base_g;
Eigen::Vector3d prev_a = base_a;
```

对每一行：

1. 计算该样本对应在 `[t0, t1]` 中的时间区间：

   ```cpp
   okvis::Time a0 = (i == 0) ? t0 : imu[i].timeStamp;
   okvis::Time a1 = (i+1 < M) ? imu[i+1].timeStamp : t1;
   double dt = (a1 - a0).toSec();
   if (!(dt > 0.0)) dt = fallbackDt;
   ```

2. 从文件读入 raw 值：

   ```cpp
   Eigen::Vector3d g_raw(x1,x2,x3);
   Eigen::Vector3d a_raw(y1,y2,y3);

   if (isVariance) {
     // 若理解为方差，则先截断为非负，再开方并除以 sqrt(dt) 得到密度
     g_raw = g_raw.cwiseMax(0.0).cwiseSqrt() / sqrt(max(dt,1e-6));
     a_raw = a_raw.cwiseMax(0.0).cwiseSqrt() / sqrt(max(dt,1e-6));
   }
   ```

3. 处理 NaN/Inf：

   ```cpp
   for k in 0..2:
     if !finite(g_raw[k]) g_raw[k] = (i>0? prev_g[k] : base_g[k]);
     if !finite(a_raw[k]) a_raw[k] = (i>0? prev_a[k] : base_a[k]);
   ```

4. 夹紧在全局范围 `[min, max]` 之内 + 限制相邻步的变化比例：

   ```cpp
   Eigen::Vector3d g_clamped = g_raw.cwiseMax(min_g).cwiseMin(max_g);
   Eigen::Vector3d a_clamped = a_raw.cwiseMax(min_a).cwiseMin(max_a);

   for axis k:
     lo_g = prev_g[k] / ratioLimit; hi_g = prev_g[k] * ratioLimit;
     lo_a = prev_a[k] / ratioLimit; hi_a = prev_a[k] * ratioLimit;
     g_clamped[k] = clamp(g_clamped[k], lo_g, hi_g);
     a_clamped[k] = clamp(a_clamped[k], lo_a, hi_a);
   ```

5. EMA 平滑（指数滑动平均）：

   ```cpp
   double alpha = 1.0;
   if (halfLifeSec > 0.0) {
     alpha = 1.0 - pow(0.5, dt / halfLifeSec);
     alpha = clamp(alpha, 0.0, 1.0);
   }

   Eigen::Vector3d g_smooth = prev_g + alpha * (g_clamped - prev_g);
   Eigen::Vector3d a_smooth = prev_a + alpha * (a_clamped - prev_a);

   prev_g = g_smooth;
   prev_a = a_smooth;
   ```

6. 写入 `PerAxisTableSchedule::Interval`：

   ```cpp
   Interval I;
   I.t0 = a0; I.t1 = a1;
   I.sgg = g_smooth;
   I.saa = a_smooth;
   intervals.push_back(I);
   ```

最终返回：

```cpp
return std::make_shared<PerAxisTableSchedule>(std::move(intervals));
```

`PerAxisTableSchedule::query()` 会在给定 `[t0,t1]` 上挑选**重叠时长最大**的那个 interval 的 `sgg/saa` 作为该步噪声。

---

## 4. Python 端：IMU 特征与神经网络

### 4.1 顶层脚本：imu_uncertainty/predict_once.py

#### 4.1.1 读取二进制输入

```python
def read_input_bin(p: Path):
    with open(p, 'rb') as f:
        buf = f.read()
    off = 0
    def read(fmt, count=1):
        ...  # struct.unpack
    K    = read('i')
    t_ns = read('q', K)
    gx   = read('d', K); gy = ...; gz = ...
    ax   = read('d', K); ay = ...; az = ...
    return K, t_ns, gx, gy, gz, ax, ay, az
```

#### 4.1.2 基准噪声：标定 JSON / 环境变量

```python
def load_nominal_from_calibrator(fold_root: Path):
    for name in ['calibrator_oof_imu.json', 'calibrator_oof.json', 'imu_calibrator.json', 'calibrator.json']:
        p = fold_root / name
        if p.exists():
            J = json.load(open(p))
            # 优先从 JSON 里读 sigma_g_c / sigma_a_c
            sg = _vec3(J.get('sigma_g_c', None), float(os.getenv('OKVIS_IMU_SIGMA_G_C', '0.02')))
            sa = _vec3(J.get('sigma_a_c', None), float(os.getenv('OKVIS_IMU_SIGMA_A_C', '0.2')))
            return sg, sa
    # 否则回退到 env 或默认
    sg = float(os.getenv('OKVIS_IMU_SIGMA_G_C', '0.02'))
    sa = float(os.getenv('OKVIS_IMU_SIGMA_A_C', '0.2'))
    return np.array([sg,sg,sg]), np.array([sa,sa,sa])
```

#### 4.1.3 时间间隔 dt 估计

```python
def _compute_dt_sec(t_ns: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ns, dtype=np.int64)
    if t.size == 0: ...
    if t.size == 1:
        md = float(os.getenv('OKVIS_IMU_RATE_HZ', '200'))
        return np.full((1,), 1.0/md)
    d = np.diff(t) * 1e-9
    md = np.median(d[d>0]) if any(d>0) else 1/200
    d = np.concatenate(([md], d))
    d = np.where(d<=0, md, d)
    return d
```

#### 4.1.4 加载插件（真正 NN 实现）

```python
def _try_import_plugin(fold_root: Path):
    # 优先：fold_root 下的 predict_once_impl.py / infer.py / runner.py
    # 回退：仓库内 imu_uncertainty/imu_mh/predict_once_impl.py
```

#### 4.1.5 校准器：对 NN 输出做非线性校准

```python
def _apply_calibrator_if_any(route: str, e2: np.ndarray, fold_root: Path) -> np.ndarray:
    p = _find_calibrator_json(fold_root, route)
    if not p: return e2
    J = json.load(open(p))
    # 支持：全局 alpha/beta、per-axis alpha/beta、甚至 piecewise bins+betas
    # 在 log(e2) 域做仿射 + 分段偏移
```

#### 4.1.6 主逻辑 main()

```python
def main():
    parser.add_argument('--input_bin', required=True)
    parser.add_argument('--fold_root', required=True)
    parser.add_argument('--output_txt', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imu_output_type', default='density')  # 目前 C++ 端通过 YAML 控制

    K, tns, gx,gy,gz, ax,ay,az = read_input_bin(...)
    dt = _compute_dt_sec(tns)
    sgg_nom, saa_nom = load_nominal_from_calibrator(fold_root)
    sgg = np.repeat(sgg_nom[None,:], K, axis=0)
    saa = np.repeat(saa_nom[None,:], K, axis=0)

    predict = _try_import_plugin(fold_root)
    if predict is not None:
        res = predict(..., device=args.device, fold_root=str(fold_root))
        if isinstance(res, dict):
            mode = res.get('mode', 'density').lower()
            if 'sgg' in res and 'saa' in res:
                # 直接返回密度 or 方差
            elif 'e2_gyr' in res and 'e2_acc' in res:
                # e2 先通过 calibrator，再乘 dt，最后 sqrt 得到密度

    # 清理非有限值 / shape 错误
    _write_output(out_path, sgg, saa)
```

输出 `.txt` 即前面 C++ 所消费的格式。

### 4.2 模型与特征：imu_uncertainty/imu_mh/predict_once_impl.py

#### 4.2.1 特征工程 `_compute_dual_feats`

输入：

- `A`：`(K,3)` 加速度
- `W`：`(K,3)` 角速度

输出：

- `feats_base`：`(K,12)`，基于模长、加速度/角速度变化、统计量、频谱特征等
- `feats_axes`：`(K,18)`，分别对 x/y/z 轴做窗口化统计与频谱

使用滑动窗口、FFT 等构造：

- 标量特征（模长、jerk、std、MAD、频谱高频能量、熵、峰值频率、零交叉率等）
- 轴向特征（每个轴的 std、jerk、高频能量）

#### 4.2.2 路由 acc/gyr、加载多折模型

```python
def _find_route_folds(fold_root, route):
    # 在 fold_root 及其 parent 下搜索匹配 acc/gyr 的 best.pt
    # 使用 OKVIS_IMU_SCENE 优先选择包含场景名的路径
```

环境变量控制：

- `OKVIS_IMU_SCENE`：过滤包含特定场景名的模型
- `OKVIS_IMU_MAX_FOLDS`：最大 ensemble 折数
- `OKVIS_NN_PRECISION`：`fp16` 时启用半精度

#### 4.2.3 模型结构 `_IMUSA3`

- TCN（多层因果 1D Conv）+ 可选 Transformer encoder
- 输出为 log-variance：`logv (B,T,3)`
- 再 `exp` → `e2`：每时刻每轴的**方差**

#### 4.2.4 predict() 顶层接口

```python
def predict(**kwargs):
    K = int(kwargs['K'])
    ax,ay,az,gx,gy,gz = ...
    A = stack(ax,ay,az)  # (K,3)
    W = stack(gx,gy,gz)  # (K,3)

    # 读取 feature 参数
    win  = int(os.getenv('OKVIS_IMU_FEATS_WIN', '128'))
    nfft = int(os.getenv('OKVIS_IMU_FEATS_NFFT', '128'))
    fc   = float(os.getenv('OKVIS_IMU_FEATS_FC', '0.3'))
    dtv  = float(os.getenv('OKVIS_IMU_DT', '0.005'))
    dyn_axes = os.getenv('OKVIS_IMU_FEATS_DYN_AXES', '1') not in ('0','false','False')

    feats_base, feats_axes = _compute_dual_feats(A,W, win=win, dt=dtv,...)
    X_acc = concat([A, feats_base, feats_axes], axis=-1)  # (K,33)
    X_gyr = concat([W, feats_base, feats_axes], axis=-1)

    e2_acc = _infer_route(X_acc, 'acc', device, fold_root)
    e2_gyr = _infer_route(X_gyr, 'gyr', device, fold_root)

    if e2_acc is None or e2_gyr is None:
        # 模型或 scaler 不可用 → 回退到 nominal sigmas
        return {'mode':'density', 'sgg':..., 'saa':...}

    return {
      'mode': 'variance',
      'e2_acc': np.asarray(e2_acc),
      'e2_gyr': np.asarray(e2_gyr),
      'X_acc_shape': X_acc.shape,
      'X_gyr_shape': X_gyr.shape,
    }
```

> 与 C++ 的 `imuOutputType` 联动方式是：插件输出 `variance`，但会在 `predict_once.py` 里乘 dt 并开方，写出**密度**到 `.txt`，而 C++ 侧 YAML 中使用 `imuOutputType: density`，避免重复开方。

---

## 5. YAML 配置与运行开关

### 5.1 VioParameters.nn 结构与默认值

`okvis_common/include/okvis/Parameters.hpp`：

```cpp
struct VioParameters {
  ...
  struct Nn {
    bool   enableVisNN       = true;
    bool   enableImuNN       = false;
    double imuSigmaMinFactor = 0.5;
    double imuSigmaMaxFactor = 10.0;
    double imuEmaHalfLifeMs  = 15.0;
    double imuRatioLimit     = 2.0;
    std::string imuOutputType = "density";
  } nn;
  ...
};
```

`VioParametersReader.cpp` 从 YAML 中读取：

```cpp
if (file["nn"].isMap()) {
  parseBoolean(file["nn"]["enableVisNN"], vioParameters_.nn.enableVisNN);
  parseBoolean(file["nn"]["enableImuNN"], vioParameters_.nn.enableImuNN);
  if (file["nn"]["imuSigmaMinFactor"].isReal()) ...
  if (file["nn"]["imuSigmaMaxFactor"].isReal()) ...
  if (file["nn"]["imuEmaHalfLifeMs"].isReal()) ...
  if (file["nn"]["imuRatioLimit"].isReal()) ...
  if (file["nn"]["imuOutputType"].isString()) {
    std::string s = (std::string)file["nn"]["imuOutputType"];
    vioParameters_.nn.imuOutputType = s.substr(0, s.find(" "));
  }
}
```

### 5.2 示例：`config_fpga_p2_euroc_imu_only.yaml`

末尾的 `nn` 段：

```yaml
nn:
    enableVisNN: 0        # 关闭视觉 NN
    enableImuNN: 1        # 开启 IMU NN
    imuOutputType: density
    imuSigmaMinFactor: 0.5
    imuSigmaMaxFactor: 10.0
    imuEmaHalfLifeMs: 15.0
    imuRatioLimit: 2.0
```

- `enableImuNN: 1`
  - 使 `okvis_app_synchronous` 注册 `imu_factory`
  - `ThreadedKFVio` 在 `matchingLoop` 中构建 schedule
  - `Estimator` 把 schedule 挂到新的 `ImuError` 上
- `imuOutputType: density`
  - `BuildImuScheduleFromPython` 认为 `.txt` 里的数字已经是**噪声密度**，不再做方差→密度的转换
- `imuSigmaMinFactor / MaxFactor`
  - 将 NN 输出夹紧在 `[factor * base_sigma, factor2 * base_sigma]` 范围
- `imuEmaHalfLifeMs`
  - EMA 半衰期（毫秒），控制时间平滑强度
- `imuRatioLimit`
  - 控制相邻时间步 sigma 变化的倍率上限（例如 2.0 → 不能一步内翻倍以上）

### 5.3 常用环境变量清单

**C++ 侧**：

- `OKVIS_PYTHON_CMD`
  - 例：`python`、`wsl python3`
- `OKVIS_IMU_FOLD_ROOT`
  - 覆盖默认 `imu_uncertainty/imu_mh`
- `OKVIS_NN_DAEMON`
  - `1/true/TRUE`：启用守护进程模式
- `OKVIS_NN_WAIT_MS`
  - 轮询 `.txt` 输出的超时毫秒数
- `OKVIS_NN_DEVICE`
  - 传到 Python 的 `--device`，例如 `cpu`, `cuda`, `cuda:0`

**Python / 模型 侧**：

- 标定与基准噪声：
  - `OKVIS_IMU_SIGMA_G_C`, `OKVIS_IMU_SIGMA_A_C`
  - `OKVIS_IMU_RATE_HZ`
  - `OKVIS_IMU_SCENE`：在多场景 calibrator / model 路径中筛选
- 特征与时间相关：
  - `OKVIS_IMU_FEATS_WIN`：滑窗长度
  - `OKVIS_IMU_FEATS_NFFT`：FFT 点数
  - `OKVIS_IMU_FEATS_FC`：高频能量分割点
  - `OKVIS_IMU_DT`：特征计算用的 dt（秒）
  - `OKVIS_IMU_FEATS_DYN_AXES`：是否启用轴向特征
- 推理与性能：
  - `OKVIS_IMU_MAX_FOLDS`：最大 ensemble 折数
  - `OKVIS_NN_PRECISION`：`fp16` / `fp32`
  - `OKVIS_CUDNN_BENCH`, `OKVIS_TORCH_F32_MATMUL`

---

## 6. 实际使用建议（结合本仓库）

### 6.1 基本使用流程（IMU+视觉正常模式）

1. **准备 EuRoC 数据**
   - 假设你在 Windows 路径：`F:\SLAMdata\euroc\MH_03_medium\mav0`

2. **准备 Python 环境**
   - 启用 `conda` 环境（如 `LAP3GPU`，已装 PyTorch 等）

3. **选择配置**
   - 若同时用视觉和 IMU NN，可基于 `config_fpga_p2_euroc.yaml` 修改 `nn.enableImuNN: 1`
   - 若想专门测试 IMU NN，可直接用 `config_fpga_p2_euroc_imu_only.yaml`

4. **选择是否使用 daemon**

   - 简单起见，可先用**非 daemon 模式**：

     ```powershell
     $env:OKVIS_PYTHON_CMD = "wsl python3"   # 若模型在 WSL 中跑
     $env:OKVIS_NN_DEVICE  = "cuda:0"       # or "cpu"
     $env:OKVIS_NN_DAEMON  = "0"           # 默认即可
     ```

   - 若要提高速度，则：
     1. 启动 daemon（在 WSL）：

        ```bash
        cd /mnt/f/LOCATE/okvis-master
        python imu_uncertainty/serve_imu_daemon.py \
          --tmp_dir   /mnt/f/LOCATE/okvis-master/imu_uncertainty/tmp \
          --fold_root /mnt/f/LOCATE/okvis-master/imu_uncertainty/imu_mh \
          --device cuda:0 --sleep_ms 20 --verbose
        ```

     2. Windows 侧设置：

        ```powershell
        $env:OKVIS_PYTHON_CMD = "wsl python3"
        $env:OKVIS_NN_DAEMON  = "1"        # 告诉 C++ 使用 daemon 模式
        $env:OKVIS_NN_WAIT_MS = "3000"     # 等 3 秒
        ```

5. **运行 okvis_app_synchronous**（示例）

   在 WSL 或相应 build 目录：

   ```bash
   ./okvis_app_synchronous \
     ../config/config_fpga_p2_euroc_imu_only.yaml \
     /mnt/f/SLAMdata/euroc/MH_03_medium/mav0
   ```

   - 若 `enableImuNN: 1` 且 Python 侧工作正常：
     - 终端 log 中会有关于 IMU schedule 构建和 NN 调用的日志（可在 C++/Python 中进一步加 log）
     - IMU 因子权重将随状态改变（比如静止段 sigma 小，剧烈运动段 sigma 大）

### 6.2 推理提速指南（重点）

IMU NN 这条链路的耗时通常来自：

- **Python 进程启动/导入**（非 daemon 模式每个 IMU 窗口都会启动一次 `python`）
- **模型加载**（多折 ensemble、`torch.load`、scaler 读取）
- **特征计算**（滑窗 + FFT，见 `_compute_dual_feats`）
- **CPU↔GPU 数据搬运**（主要在 `torch.from_numpy(...).to(cuda)`）
- **tmp 目录 .bin/.txt 文件 IO**（daemon 仍需要，但比反复启动 Python 便宜得多）

建议按“收益从大到小”依次启用：

#### 6.2.1 优先使用 daemon（收益最大）

- 目的：让模型常驻内存，避免反复启动 Python + 反复加载模型。
- 你已经在 6.1 里看到基本用法；这里补充两点常用调参：
  - daemon 启动时 `--sleep_ms` 设小一些（例如 `10~20`）可以减少 `.txt` 出现的等待延迟（但会更频繁轮询）。
  - Windows 侧 `OKVIS_NN_WAIT_MS` 建议留到 `3000` 左右，避免偶发 GPU 抖动导致 C++ 超时。

#### 6.2.2 GPU + 限制 ensemble 折数（收益很大）

- `OKVIS_NN_DEVICE=cuda:0`
- `OKVIS_IMU_MAX_FOLDS`
  - `0`：不限制（会把搜到的 fold 全部 ensemble，最慢）
  - `1`/`2`：速度明显提升，效果再按需要权衡

#### 6.2.3 fp16（GPU 上收益明显）

- `OKVIS_NN_PRECISION=fp16`

仅当模型实际跑在 CUDA 时生效（`OKVIS_NN_DEVICE` 且 `torch.cuda.is_available()`）。

#### 6.2.4 cuDNN benchmark / matmul 精度（看平台）

这两项在 `imu_uncertainty/imu_mh/predict_once_impl.py` import 时设置：

- `OKVIS_CUDNN_BENCH=1`
- `OKVIS_TORCH_F32_MATMUL=high`（也可 `medium`/`highest`）

#### 6.2.5 降低特征开销（CPU 瓶颈时有效）

特征工程里 FFT/轴向窗口的开销不小，可以用这些环境变量减负：

- `OKVIS_IMU_FEATS_DYN_AXES=0`：关闭轴向动态特征
- `OKVIS_IMU_FEATS_WIN=64`：缩短滑窗（默认 `128`）
- `OKVIS_IMU_FEATS_NFFT=64`：降低 FFT 点数（默认 `128`）

说明：这些会改变模型输入分布，可能影响效果；一般建议先做“daemon + 限 folds + fp16”。

#### 6.2.6 tmp IO 小建议

- 确保 `imu_uncertainty/tmp` 在本地 SSD 上（不要网络盘/慢盘）。
- daemon 长时间运行时可定期清理旧 `.bin/.txt`，避免目录过大导致轮询变慢。

#### 6.2.7 一套速度优先的环境变量（可直接复制）

Windows PowerShell（运行 `okvis_app_synchronous` 前设置）：

```powershell
$env:OKVIS_PYTHON_CMD = "wsl python3"
$env:OKVIS_NN_DAEMON  = "1"
$env:OKVIS_NN_WAIT_MS = "3000"
$env:OKVIS_NN_DEVICE  = "cuda:0"

$env:OKVIS_IMU_MAX_FOLDS = "1"
$env:OKVIS_NN_PRECISION  = "fp16"
$env:OKVIS_CUDNN_BENCH   = "1"
$env:OKVIS_TORCH_F32_MATMUL = "high"

$env:OKVIS_IMU_FEATS_DYN_AXES = "0"
$env:OKVIS_IMU_FEATS_WIN      = "64"
$env:OKVIS_IMU_FEATS_NFFT     = "64"
```

WSL（先启动 daemon，模型常驻）：

```bash
cd /mnt/f/LOCATE/okvis-master
python imu_uncertainty/serve_imu_daemon.py \
  --tmp_dir   /mnt/f/LOCATE/okvis-master/imu_uncertainty/tmp \
  --fold_root /mnt/f/LOCATE/okvis-master/imu_uncertainty/imu_mh \
  --device cuda:0 --sleep_ms 15 --verbose
```

### 6.3 排错思路

- `.bin`/`.txt` 没有生成：
  - 检查当前工作目录，`imu_uncertainty/tmp` 是否存在
  - 检查 `predict_once.py` 路径是否被找到
  - 在命令行手动跑一次 `predict_once.py` 看是否报错
- `.txt` 总是只有 `K=0` 或 `okAll=false`：
  - 看 Python 侧是否抛异常（daemon 有详细 traceback）
  - 模型路径是否正确（`fold_root` & `OKVIS_IMU_SCENE`）
- 运行正常但效果不明显：
  - 打印 / 可视化一下 `.txt` 中的 `sgg/saa` 分布
  - 调整 YAML 中的 `imuSigmaMinFactor/MaxFactor`、`imuEmaHalfLifeMs`、`imuRatioLimit`

---

## 7. 小结

- C++ 端通过 `ImuNoiseSchedule` + `ImuError` 的组合，把 IMU NN 融入到 Ceres 优化中，作用是**动态调整 IMU 因子的协方差**。
- Python 端负责：
  - 从 `.bin` 中读取原始 IMU 序列
  - 提取时域/频域特征
  - 用多折 PyTorch 模型预测**每时刻每轴的噪声方差**
  - 结合 calibrator JSON 做非线性校准，输出 per-sample 密度
- YAML 中的 `nn.*` 和一堆环境变量共同控制：
  - 是否启用 NN
  - 噪声输出解释（variance vs density）
  - 噪声范围、平滑、时间常数
  - 推理设备、模型路径等

如果你后续想：

- 换自己的 IMU 模型（不同场景/数据集）；
- 调整噪声范围或平滑策略；
- 或者把 IMU NN 改成输出不同形式（例如只输出比例因子 alpha），

可以在此基础上分别动：`predict_once_impl.py`（模型）、`predict_once.py`（协议）、`BuildImuScheduleFromPython`（解释输出）、以及 `VioParameters.nn`（控制策略）。
