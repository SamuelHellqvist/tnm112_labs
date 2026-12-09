#______________________________________________
# samuels computer, Intel Arc 130V (shared 8 GB
#______________________________________________


# import time
# import torch

# print("torch:", torch.__version__)
# print("XPU available:", torch.xpu.is_available())
# print("GPU:", torch.xpu.get_device_name(0))

# x = torch.randn(4000, 4000)

# # CPU
# start = time.time()
# for _ in range(10):
#     y = x @ x
# print("CPU:", round(time.time() - start, 2), "s")

# # GPU (the first run includes warm-up, so run the script twice)
# xg = x.to("xpu")
# torch.xpu.synchronize()
# start = time.time()
# for _ in range(10):
#     yg = xg @ xg
# torch.xpu.synchronize()
# print("GPU:", round(time.time() - start, 2), "s")

#______________________________________________
# deemas computer, 
#______________________________________________