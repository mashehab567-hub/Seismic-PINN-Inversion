import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from src.model import SeismicPINN, get_physics_loss

# إعداد البيانات
model = SeismicPINN()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# نقاط عشوائية للتدريب
x = torch.linspace(0, 100, 50).view(-1, 1).repeat(1, 50).view(-1, 1)
z = torch.linspace(0, 100, 50).repeat(50).view(-1, 1)
t = torch.ones_like(x) * 0.2 # لحظة زمنية معينة (0.2 ثانية)

print("جاري استخراج التوقعات البصرية...")

for epoch in range(501):
    optimizer.zero_grad()
    # هنا بنستخدم السرعة اللي الموديل بيحاول يتعلمها
    loss = get_physics_loss(model, x, z, t, 2000.0) 
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Progress: {epoch}/500 | Loss: {loss.item():.4f}")

# رسم النتيجة النهائية
u_pred = model(x, z, t).detach().numpy().reshape(50, 50)

plt.figure(figsize=(6, 5))
plt.imshow(u_pred.T, cmap='RdBu', extent=[0, 100, 100, 0])
plt.colorbar(label='Predicted Wave Amplitude')
plt.title('PINN Predicted Wavefield at t=0.2s')
plt.savefig('pinn_prediction.png')
print("تم حفظ النتيجة النهائية في pinn_prediction.png")