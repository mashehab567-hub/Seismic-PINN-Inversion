import torch
import torch.nn as nn

class SeismicPINN(nn.Module):
    def __init__(self):
        super(SeismicPINN, self).__init__()
        # الشبكة هتاخد 3 مدخلات: x, z, t
        # وهتطلع مخرج واحد: u (قيمة الموجة في اللحظة دي والمكان ده)
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        # هنخلي السرعة قيمة "قابلة للتعلم" ونبدأها برقم غلط (مثلاً 1500)
        self.v_param = nn.Parameter(torch.tensor([1500.0]))

    def forward(self, x, z, t):
        # تجميع المدخلات في مصفوفة واحدة
        inputs = torch.cat([x, z, t], dim=1)
        return self.net(inputs)

# دالة لحساب الـ Physics Loss (قلب المشروع)
def get_physics_loss(model, x, z, t, velocity):
    # لازم نخلي بايثون يراقب المدخلات عشان يعرف يشتقهم
    x.requires_grad_(True)
    z.requires_grad_(True)
    t.requires_grad_(True)

    u = model(x, z, t)

    # المشتقات الأولى
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_z = torch.autograd.grad(u, z, torch.ones_like(u), create_graph=True)[0]

    # المشتقات الثانية (عشان نوصل لمعادلة الموجة)
    u_tt = torch.autograd.grad(u_t, t, torch.ones_like(u_t), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    u_zz = torch.autograd.grad(u_z, z, torch.ones_like(u_z), create_graph=True)[0]

    # معادلة الموجة: u_tt - V^2 * (u_xx + u_zz) = 0
    # الـ Physics Loss هو الفرق ده.. كل ما يقرب للصفر، الشبكة تبقى "فهمت" فيزياء صح
    physics_residual = u_tt - (velocity**2) * (u_xx + u_zz)
    loss = torch.mean(physics_residual**2)
    return loss