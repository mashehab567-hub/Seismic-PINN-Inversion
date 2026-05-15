
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.optim as optim
from src.model import SeismicPINN, get_physics_loss
import torch
import torch.optim as optim
from src.model import SeismicPINN, get_physics_loss

# 1. إعداد بيانات تدريب وهمية (Collocation Points)
# في الـ PINN إحنا بنختار نقط عشوائية جوة الأرض وبنخلي الشبكة تتدرب عليها
num_points = 5000
x = torch.rand(num_points, 1) * 100
z = torch.rand(num_points, 1) * 100
t = torch.rand(num_points, 1) * 0.5
v = 2000.0 # سرعة تقريبية للتدريب الأول

model = SeismicPINN()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("بدء تدريب الشبكة العصبية على فهم الفيزياء...")

# 2. حلقة التدريب (Training Loop)
for epoch in range(1001):
    optimizer.zero_grad()
    
    # حساب خسارة الفيزياء
    loss = get_physics_loss(model, x, z, t, v)
    
    loss.backward()
    optimizer.step()
    
    if epoch % 200 == 0:
        print(f"Epoch {epoch} | Physics Loss: {loss.item():.6f}")

print("مبروك! الشبكة العصبية بدأت تفهم إزاي الموجة بتتحرك رياضياً.")