
import os
import struct
import numpy as np
import subprocess
import sys

def create_dummy_bin(filename, K=100):
    t_ns = np.arange(K, dtype=np.int64) * 5000000 # 200 Hz = 5ms = 5e6 ns
    gx = np.random.randn(K) * 0.01
    gy = np.random.randn(K) * 0.01
    gz = np.random.randn(K) * 0.01
    ax = np.random.randn(K) * 0.1
    ay = np.random.randn(K) * 0.1
    az = np.random.randn(K) * 9.81

    with open(filename, 'wb') as f:
        f.write(struct.pack('i', K))
        f.write(t_ns.tobytes())
        f.write(gx.tobytes())
        f.write(gy.tobytes())
        f.write(gz.tobytes())
        f.write(ax.tobytes())
        f.write(ay.tobytes())
        f.write(az.tobytes())

def read_txt_output(filename):
    data = []
    with open(filename, 'r') as f:
        line = f.readline() # K
        for line in f:
            parts = list(map(float, line.strip().split()))
            data.append(parts)
    return np.array(data)

def main():
    bin_file = "debug_imu.bin"
    txt_file = "debug_imu.txt"
    create_dummy_bin(bin_file)
    
    script_path = os.path.join("imu_uncertainty", "predict_once.py")
    fold_root = os.path.join("imu_uncertainty", "imu_mh")
    
    cmd = [sys.executable, script_path, 
           "--input_bin", bin_file,
           "--fold_root", fold_root,
           "--output_txt", txt_file,
           "--device", "cpu"]
    
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)
    
    if result.returncode == 0 and os.path.exists(txt_file):
        data = read_txt_output(txt_file)
        print("Output shape:", data.shape)
        if data.shape[0] > 0:
            print("First row:", data[0])
            sgg = data[:, 0:3]
            saa = data[:, 3:6]
            print("Mean SGG:", np.mean(sgg, axis=0))
            print("Mean SAA:", np.mean(saa, axis=0))
            
            # Check magnitude
            # Expected roughly 1.7e-4 for gyro if falling back to euroc nominal?
            # Or whatever the env vars are.
            
    else:
        print("Failed to run predict_once.py")

if __name__ == "__main__":
    main()
