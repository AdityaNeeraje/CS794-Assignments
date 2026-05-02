import subprocess

file = "cuda5"

subprocess.run(["nvcc", "-lcublas", f"{file}.cu", "-o", file], check=True)
def mul_range(start, stop, step):
    result = start
    while result < stop:
        yield result
        result*=step

values = []
for n in mul_range(1024, 1024*64, 2):
    result = subprocess.run(["time", f"./{file}", str(n)], capture_output=True, text=True)
    print("time for n =", n)
    values.append(float(result.stderr[:result.stderr.find("user")]))

import matplotlib.pyplot as plt 
plt.plot(list(mul_range(1024, 1024*64, 2)), values)
plt.xlabel("Matrix Size (N x N)")
plt.ylabel("Time (seconds)")
plt.title("Time taken for Matrix Multiplication on GPU")
plt.xscale("log", base=2)
plt.grid()
plt.savefig(f"{file}.png")