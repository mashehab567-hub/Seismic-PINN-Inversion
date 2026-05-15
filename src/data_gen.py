import numpy as np
import matplotlib.pyplot as plt

def run_wave_simulation():
    # 1. الإعدادات (Parameters)
    nx, nz = 100, 100    # حجم الشبكة
    nt = 500             # عدد الخطوات الزمنية (الوقت)
    dx = dz = 10.0       # المسافة بين كل نقطة والتانية (10 متر)
    dt = 0.001           # الخطوة الزمنية (1 ملي ثانية)
    
    # 2. الموديل اللي أنت لسه عامله (Velocity Model)
    v = np.full((nx, nz), 2000.0)
    v[:, nz//2:] = 3500.0
    
    # 3. تحضير المصفوفات (Wavefield)
    # u_now هي حالة الموجة دلوقتي، u_past حالتها اللي فاتت، u_next اللي جاية
    u_past = np.zeros((nx, nz))
    u_now = np.zeros((nx, nz))
    u_next = np.zeros((nx, nz))
    
    # 4. مصدر الموجة (Source) - هنحطه في نص السطح
    src_x, src_z = nx // 2, 2 
    
    # مكان لتخزين لقطات للموجة عشان نشوفها فيديو
    frames = []

    print("بدء المحاكاة الفيزيائية... انتظر لحظة")
    
    # 5. حلقة الوقت (Time Loop) - حل معادلة الموجة بالفروق المحدودة
    for it in range(nt):
        # إضافة نبضة المصدر (Source Injection)
        if it < 50: # المصدر بيشتغل في أول 50 خطوة بس
            u_now[src_x, src_z] += np.sin(2 * np.pi * 30 * it * dt)
            
        # معادلة الفروق المحدودة (Finite Difference)
        # دي بتهسب انتشار الموجة يمين وشمال وفوق وتحت
        for i in range(1, nx-1):
            for j in range(1, nz-1):
                laplacian = (u_now[i+1, j] - 2*u_now[i, j] + u_now[i-1, j]) / dx**2 + \
                            (u_now[i, j+1] - 2*u_now[i, j] + u_now[i, j-1]) / dz**2
                
                u_next[i, j] = 2*u_now[i, j] - u_past[i, j] + (v[i, j]**2) * (dt**2) * laplacian
        
        # تحديث المصفوفات للخطوة الجاية
        u_past[:] = u_now[:]
        u_now[:] = u_next[:]
        
        # خد لقطة كل 100 خطوة عشان نشوف التطور
        if it % 100 == 0:
            frames.append(u_now.copy())

    # 6. رسم النتائج
    fig, axes = plt.subplots(1, len(frames), figsize=(15, 4))
    for idx, frame in enumerate(frames):
        axes[idx].imshow(frame.T, cmap='RdBu', vmin=-0.01, vmax=0.01)
        axes[idx].set_title(f'Time Step: {idx*100}')
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('wave_propagation.png')
    print("تم حفظ لقطات انتشار الموجة في wave_propagation.png")

if __name__ == "__main__":
    run_wave_simulation()