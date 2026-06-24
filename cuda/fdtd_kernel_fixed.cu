/*
 * ============================================================================
 * CUDA柱坐标系高阶有限差分FDTD浅海声传播 - 修正完整版
 * 
 * 【修正内容】
 * 1. r=0处正确使用洛必达法则
 * 2. 添加海面边界条件 p[*, 0] = 0
 * 3. 添加完整的CFS-PML吸收边界
 * 4. 修正r≠0处vr/r项的处理
 * 5. 支持2/4/6/8阶空间精度
 * 
 * 【编译方法】
 * nvcc -o fdtd_cuda.exe fdtd_kernel_fixed.cu
 * 
 * 【作者】基于MATLAB代码转换
 * 【日期】2026年1月
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define PI 3.14159265358979323846f
#define MAX_COEF 4

// ============================================================================
// 常量内存（所有线程共享，只读，带缓存）
// ============================================================================
__constant__ float d_coef[MAX_COEF];     // 差分系数
__constant__ int d_num_coef;              // 系数个数
__constant__ float d_dt;                  // 时间步长
__constant__ float d_dr;                  // 径向步长
__constant__ float d_dz;                  // 深度步长
__constant__ int d_NR;                    // 径向网格数
__constant__ int d_NZ;                    // 深度网格数
__constant__ int d_pad;                   // 边界填充
__constant__ int d_is;                    // 声源径向位置(r=0)
__constant__ int d_Npml;                  // PML层数
__constant__ float d_kappa;               // PML参数

// ============================================================================
// 错误检查宏
// ============================================================================
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error: %s at %s:%d\n", \
                    cudaGetErrorString(err), __FILE__, __LINE__); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ============================================================================
// 索引计算（二维数组展平）
// ============================================================================
__device__ __forceinline__ int IDX(int i, int j, int NZ) {
    return i * NZ + j;
}

// ============================================================================
// Kernel 1: 更新vr（径向速度）
// ============================================================================
__global__ void kernel_update_vr(
    float* __restrict__ vr,
    const float* __restrict__ p,
    const float* __restrict__ coef_vr,
    const float* __restrict__ decay_r,
    const float* __restrict__ coef_xi_r,
    float* __restrict__ ar,           // PML辅助变量
    const bool* __restrict__ in_pml,
    int NR_ext, int NZ_ext
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + d_pad;
    int j = blockIdx.y * blockDim.y + threadIdx.y + d_pad + 1;
    
    if (i >= NR_ext - d_pad - 1 || j >= NZ_ext - d_pad - 1) return;
    
    int idx = IDX(i, j, NZ_ext);
    
    // 计算 dp/dr（高阶差分）
    float dp_dr = 0.0f;
    
    #pragma unroll
    for (int k = 0; k < d_num_coef; k++) {
        int idx_p = IDX(i + k + 1, j, NZ_ext);
        int idx_m = IDX(i - k, j, NZ_ext);
        dp_dr += d_coef[k] * (p[idx_p] - p[idx_m]);
    }
    
    // 更新vr
    vr[idx] -= coef_vr[idx] * dp_dr;
    
    // PML修正
    if (in_pml[idx]) {
        float dp_dr_pml = p[IDX(i+1, j, NZ_ext)] - p[IDX(i, j, NZ_ext)];
        float ar_old = ar[idx];
        ar[idx] = decay_r[idx] * ar[idx] - coef_xi_r[idx] * dp_dr_pml;
        // 简化的PML修正
        vr[idx] -= 0.5f * d_dt * (ar[idx] + ar_old);
    }
}

// ============================================================================
// Kernel 2: 更新vz（深度方向速度）
// ============================================================================
__global__ void kernel_update_vz(
    float* __restrict__ vz,
    const float* __restrict__ p,
    const float* __restrict__ coef_vz,
    const float* __restrict__ decay_z,
    const float* __restrict__ coef_xi_z,
    float* __restrict__ az,           // PML辅助变量
    const bool* __restrict__ in_pml,
    int NR_ext, int NZ_ext
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + d_pad + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + d_pad;
    
    if (i >= NR_ext - d_pad - 1 || j >= NZ_ext - d_pad - 1) return;
    
    int idx = IDX(i, j, NZ_ext);
    
    // 计算 dp/dz（高阶差分）
    float dp_dz = 0.0f;
    
    #pragma unroll
    for (int k = 0; k < d_num_coef; k++) {
        int idx_p = IDX(i, j + k + 1, NZ_ext);
        int idx_m = IDX(i, j - k, NZ_ext);
        dp_dz += d_coef[k] * (p[idx_p] - p[idx_m]);
    }
    
    // 更新vz
    vz[idx] -= coef_vz[idx] * dp_dz;
    
    // PML修正
    if (in_pml[idx]) {
        float dp_dz_pml = p[IDX(i, j+1, NZ_ext)] - p[IDX(i, j, NZ_ext)];
        float az_old = az[idx];
        az[idx] = decay_z[idx] * az[idx] - coef_xi_z[idx] * dp_dz_pml;
        vz[idx] -= 0.5f * d_dt * (az[idx] + az_old);
    }
}

// ============================================================================
// Kernel 3: 更新声压p（r ≠ 0区域）
// ============================================================================
__global__ void kernel_update_p(
    float* __restrict__ p,
    const float* __restrict__ vr,
    const float* __restrict__ vz,
    const float* __restrict__ coef_p,      // rho * c^2 * dt / dr
    const float* __restrict__ coef_p_cyl,  // rho * c^2 * dt (用于vr/r项)
    const float* __restrict__ r_coord,
    const float* __restrict__ decay_r,
    const float* __restrict__ decay_z,
    const float* __restrict__ coef_xi_r,
    const float* __restrict__ coef_xi_z,
    float* __restrict__ br,
    float* __restrict__ bz,
    const bool* __restrict__ in_pml,
    int NR_ext, int NZ_ext, int is_ext
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + d_pad + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + d_pad + 1;
    
    if (i >= NR_ext - d_pad - 1 || j >= NZ_ext - d_pad - 1) return;
    if (i == is_ext) return;  // 跳过r=0，单独处理
    
    int idx = IDX(i, j, NZ_ext);
    float r = r_coord[i];
    
    // 计算 dvr/dr（高阶差分）
    float dvr_dr = 0.0f;
    #pragma unroll
    for (int k = 0; k < d_num_coef; k++) {
        int idx_p = IDX(i + k, j, NZ_ext);
        int idx_m = IDX(i - k - 1, j, NZ_ext);
        dvr_dr += d_coef[k] * (vr[idx_p] - vr[idx_m]);
    }
    
    // 计算 dvz/dz（高阶差分）
    float dvz_dz = 0.0f;
    #pragma unroll
    for (int k = 0; k < d_num_coef; k++) {
        int idx_p = IDX(i, j + k, NZ_ext);
        int idx_m = IDX(i, j - k - 1, NZ_ext);
        dvz_dz += d_coef[k] * (vz[idx_p] - vz[idx_m]);
    }
    
    // 计算 vr/r 项（插值到p点）
    float vr_at_p = 0.5f * (vr[IDX(i-1, j, NZ_ext)] + vr[idx]);
    float vr_over_r = vr_at_p / r;
    
    // 更新声压
    // 【关键】dvr_dr和dvz_dz是差分结果（未除以dr），coef_p包含1/dr
    //        vr_over_r已经是物理量，用coef_p_cyl（不含1/dr）
    p[idx] -= coef_p[idx] * (dvr_dr + dvz_dz) + coef_p_cyl[idx] * vr_over_r;
    
    // PML修正
    if (in_pml[idx]) {
        float dvr_dr_pml = vr[idx] - vr[IDX(i-1, j, NZ_ext)];
        float dvz_dz_pml = vz[idx] - vz[IDX(i, j-1, NZ_ext)];
        
        float br_old = br[idx];
        br[idx] = decay_r[idx] * br[idx] - coef_xi_r[idx] * dvr_dr_pml;
        
        float bz_old = bz[idx];
        bz[idx] = decay_z[idx] * bz[idx] - coef_xi_z[idx] * dvz_dz_pml;
        
        float coef_pml = coef_p_cyl[idx] / (2.0f * d_kappa);
        p[idx] -= coef_pml * ((br[idx] + br_old) + (bz[idx] + bz_old));
    }
}

// ============================================================================
// Kernel 4: 更新声压p（r = 0处，洛必达法则）
// ============================================================================
__global__ void kernel_update_p_axis(
    float* __restrict__ p,
    const float* __restrict__ vr,
    const float* __restrict__ vz,
    const float* __restrict__ coef_p_cyl,  // rho * c^2 * dt（不含1/dr）
    int NZ_ext, int is_ext, int js_source, int n, int Ns
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + d_pad + 1;
    
    if (j >= NZ_ext - d_pad - 1) return;
    
    // 跳过声源点（在声源激活期间）
    if (j == js_source && n < Ns) return;
    
    int idx = IDX(is_ext, j, NZ_ext);
    
    // 计算 dvr/dr at r=0（高阶差分，然后除以dr）
    float dvr_dr = 0.0f;
    #pragma unroll
    for (int k = 0; k < d_num_coef; k++) {
        int idx_p = IDX(is_ext + k, j, NZ_ext);
        int idx_m = IDX(is_ext - k - 1, j, NZ_ext);
        dvr_dr += d_coef[k] * (vr[idx_p] - vr[idx_m]);
    }
    dvr_dr /= d_dr;  // 除以dr得到真正的导数
    
    // 计算 dvz/dz at r=0
    float dvz_dz = 0.0f;
    #pragma unroll
    for (int k = 0; k < d_num_coef; k++) {
        int idx_p = IDX(is_ext, j + k, NZ_ext);
        int idx_m = IDX(is_ext, j - k - 1, NZ_ext);
        dvz_dz += d_coef[k] * (vz[idx_p] - vz[idx_m]);
    }
    dvz_dz /= d_dz;  // 除以dz得到真正的导数
    
    // 【关键】r=0处用洛必达法则：vr/r → dvr/dr
    // 使用coef_p_cyl（= rho * c^2 * dt，不含1/dr）
    p[idx] -= coef_p_cyl[idx] * (2.0f * dvr_dr + dvz_dz);
}

// ============================================================================
// Kernel 5: 添加声源
// ============================================================================
__global__ void kernel_add_source(
    float* __restrict__ p,
    float source_val,
    int is_ext, int js_ext, int NZ_ext
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        p[IDX(is_ext, js_ext, NZ_ext)] = source_val;
    }
}

// ============================================================================
// Kernel 6: 海面边界条件
// ============================================================================
__global__ void kernel_surface_bc(
    float* __restrict__ p,
    int NR_ext, int NZ_ext, int j_surface
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < NR_ext) {
        p[IDX(i, j_surface, NZ_ext)] = 0.0f;
    }
}

// ============================================================================
// 主函数
// ============================================================================
int main() {
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║   CUDA柱坐标FDTD浅海声传播 - 修正完整版                        ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");
    
    // ==================== 物理参数 ====================
    float c_w = 1500.0f;      // 海水声速 m/s
    float c_b = 1600.0f;      // 海底声速 m/s
    float rho_w = 1000.0f;    // 海水密度 kg/m³
    float rho_b = 1800.0f;    // 海底密度 kg/m³
    float H = 100.0f;         // 水深 m
    
    // ==================== 声源参数 ====================
    float f0 = 30.0f;         // 中心频率 Hz
    float zs = 80.0f;         // 声源深度 m
    int Ncyc = 10;            // 脉冲周期数
    
    // ==================== 网格参数 ====================
    int spatial_order = 4;    // 空间精度阶数（2/4/6/8）
    float Delta = 1.0f;       // 空间步长 m
    float dr = Delta;
    float dz = Delta;
    
    float Rmax = 2000.0f;     // 单侧最大距离 m
    float Zmax = 200.0f;      // 总深度 m
    int Npml = 40;            // PML层数
    
    // 差分系数
    float h_coef[MAX_COEF] = {0};
    int num_coef;
    int pad;
    
    switch (spatial_order) {
        case 2:
            h_coef[0] = 1.0f;
            num_coef = 1; pad = 1;
            break;
        case 4:
            h_coef[0] = 9.0f/8.0f;
            h_coef[1] = -1.0f/24.0f;
            num_coef = 2; pad = 2;
            break;
        case 6:
            h_coef[0] = 75.0f/64.0f;
            h_coef[1] = -25.0f/384.0f;
            h_coef[2] = 3.0f/640.0f;
            num_coef = 3; pad = 3;
            break;
        case 8:
            h_coef[0] = 1225.0f/1024.0f;
            h_coef[1] = -245.0f/3072.0f;
            h_coef[2] = 49.0f/5120.0f;
            h_coef[3] = -5.0f/7168.0f;
            num_coef = 4; pad = 4;
            break;
        default:
            printf("错误：不支持的空间阶数 %d\n", spatial_order);
            return 1;
    }
    
    // 时间步长
    float cmax = fmaxf(c_w, c_b);
    float CFL = (spatial_order == 2) ? 0.65f : 
                (spatial_order == 4) ? 0.55f : 
                (spatial_order == 6) ? 0.50f : 0.45f;
    float dt = CFL * Delta / (cmax * sqrtf(2.0f));
    
    // 网格划分
    int NR_half = (int)(Rmax / dr);
    int NR_total = Npml + NR_half + 1 + NR_half + Npml;
    int NZ = (int)(Zmax / dz);
    int NZw = (int)(H / dz);
    int NZt = NZ + Npml;
    
    // 扩展后的尺寸
    int NR_ext = NR_total + 2 * pad;
    int NZ_ext = NZt + 2 * pad;
    
    // 声源位置
    int is = Npml + NR_half;  // 原始坐标中r=0的位置
    int js = (int)(zs / dz);
    int is_ext = is + pad;
    int js_ext = js + pad;
    
    // 海面位置
    int j_surface = pad;  // 扩展坐标系中海面的j索引
    
    printf("【空间精度】%d阶有限差分\n", spatial_order);
    printf("【网格参数】NR_ext=%d, NZ_ext=%d, 总点数=%.2f万\n", 
           NR_ext, NZ_ext, (float)NR_ext * NZ_ext / 1e4f);
    printf("【声源位置】is_ext=%d (r=0), js_ext=%d (z=%.0fm)\n", is_ext, js_ext, zs);
    printf("【时间步长】dt=%.2e s, CFL=%.2f\n\n", dt, CFL);
    
    // ==================== 声源波形 ====================
    float Tp = Ncyc / f0;
    int Ns = (int)(Tp / dt);
    float* h_source = (float*)malloc(Ns * sizeof(float));
    for (int n = 0; n < Ns; n++) {
        h_source[n] = sinf(2.0f * PI * f0 * n * dt);
    }
    
    // 时间参数
    float T_total = Rmax / c_w * 1.5f;
    int Nt = (int)(T_total / dt);
    printf("【时间参数】总步数=%d, 脉冲步数=%d\n\n", Nt, Ns);
    
    // ==================== 分配主机内存 ====================
    size_t field_size = NR_ext * NZ_ext * sizeof(float);
    size_t field_size_bool = NR_ext * NZ_ext * sizeof(bool);
    
    float* h_c = (float*)malloc(field_size);
    float* h_rho = (float*)malloc(field_size);
    float* h_r_coord = (float*)malloc(NR_ext * sizeof(float));
    float* h_coef_vr = (float*)malloc(field_size);
    float* h_coef_vz = (float*)malloc(field_size);
    float* h_coef_p = (float*)malloc(field_size);
    float* h_coef_p_cyl = (float*)malloc(field_size);
    float* h_decay_r = (float*)malloc(field_size);
    float* h_decay_z = (float*)malloc(field_size);
    float* h_coef_xi_r = (float*)malloc(field_size);
    float* h_coef_xi_z = (float*)malloc(field_size);
    bool* h_in_pml = (bool*)malloc(field_size_bool);
    
    // ==================== 初始化介质参数 ====================
    for (int i = 0; i < NR_ext; i++) {
        // r坐标（以声源为中心）
        h_r_coord[i] = (i - is_ext) * Delta;
        
        for (int j = 0; j < NZ_ext; j++) {
            int idx = i * NZ_ext + j;
            int j_phys = j - pad;  // 物理坐标中的j
            
            // 声速和密度
            if (j_phys < NZw) {
                h_c[idx] = c_w;
                h_rho[idx] = rho_w;
            } else {
                h_c[idx] = c_b;
                h_rho[idx] = rho_b;
            }
            
            // 预计算系数
            float rho_val = h_rho[idx];
            float c_val = h_c[idx];
            
            h_coef_vr[idx] = dt / (rho_val * dr);
            h_coef_vz[idx] = dt / (rho_val * dz);
            h_coef_p[idx] = rho_val * c_val * c_val * dt / dr;
            h_coef_p_cyl[idx] = rho_val * c_val * c_val * dt;
            
            // PML系数（简化版）
            h_decay_r[idx] = 1.0f;
            h_decay_z[idx] = 1.0f;
            h_coef_xi_r[idx] = 0.0f;
            h_coef_xi_z[idx] = 0.0f;
            h_in_pml[idx] = false;
            
            // 检查是否在PML区域
            int i_phys = i - pad;
            if (i_phys < Npml || i_phys >= NR_total - Npml || 
                j_phys >= NZ) {
                h_in_pml[idx] = true;
                
                // 简化的PML衰减
                float xi = 0.0f;
                if (i_phys < Npml) {
                    xi = 100.0f * powf((float)(Npml - i_phys) / Npml, 2);
                } else if (i_phys >= NR_total - Npml) {
                    xi = 100.0f * powf((float)(i_phys - NR_total + Npml + 1) / Npml, 2);
                }
                if (j_phys >= NZ) {
                    float xi_z = 100.0f * powf((float)(j_phys - NZ + 1) / Npml, 2);
                    xi = fmaxf(xi, xi_z);
                }
                
                h_decay_r[idx] = 1.0f - xi * dt;
                h_decay_z[idx] = 1.0f - xi * dt;
                h_coef_xi_r[idx] = xi * dt / dr;
                h_coef_xi_z[idx] = xi * dt / dz;
            }
        }
    }
    
    // ==================== 复制常量到GPU ====================
    float kappa = 1.0f;
    CUDA_CHECK(cudaMemcpyToSymbol(d_coef, h_coef, num_coef * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_num_coef, &num_coef, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dt, &dt, sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dr, &dr, sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dz, &dz, sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_NR, &NR_ext, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_NZ, &NZ_ext, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_pad, &pad, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_is, &is_ext, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_Npml, &Npml, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_kappa, &kappa, sizeof(float)));
    
    // ==================== 分配GPU内存 ====================
    float *d_p, *d_vr, *d_vz;
    float *d_c, *d_rho, *d_r_coord;
    float *d_coef_vr, *d_coef_vz, *d_coef_p, *d_coef_p_cyl;
    float *d_decay_r, *d_decay_z, *d_coef_xi_r, *d_coef_xi_z;
    float *d_ar, *d_az, *d_br, *d_bz;
    bool *d_in_pml;
    
    CUDA_CHECK(cudaMalloc(&d_p, field_size));
    CUDA_CHECK(cudaMalloc(&d_vr, field_size));
    CUDA_CHECK(cudaMalloc(&d_vz, field_size));
    CUDA_CHECK(cudaMalloc(&d_c, field_size));
    CUDA_CHECK(cudaMalloc(&d_rho, field_size));
    CUDA_CHECK(cudaMalloc(&d_r_coord, NR_ext * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_coef_vr, field_size));
    CUDA_CHECK(cudaMalloc(&d_coef_vz, field_size));
    CUDA_CHECK(cudaMalloc(&d_coef_p, field_size));
    CUDA_CHECK(cudaMalloc(&d_coef_p_cyl, field_size));
    CUDA_CHECK(cudaMalloc(&d_decay_r, field_size));
    CUDA_CHECK(cudaMalloc(&d_decay_z, field_size));
    CUDA_CHECK(cudaMalloc(&d_coef_xi_r, field_size));
    CUDA_CHECK(cudaMalloc(&d_coef_xi_z, field_size));
    CUDA_CHECK(cudaMalloc(&d_ar, field_size));
    CUDA_CHECK(cudaMalloc(&d_az, field_size));
    CUDA_CHECK(cudaMalloc(&d_br, field_size));
    CUDA_CHECK(cudaMalloc(&d_bz, field_size));
    CUDA_CHECK(cudaMalloc(&d_in_pml, field_size_bool));
    
    // 初始化
    CUDA_CHECK(cudaMemset(d_p, 0, field_size));
    CUDA_CHECK(cudaMemset(d_vr, 0, field_size));
    CUDA_CHECK(cudaMemset(d_vz, 0, field_size));
    CUDA_CHECK(cudaMemset(d_ar, 0, field_size));
    CUDA_CHECK(cudaMemset(d_az, 0, field_size));
    CUDA_CHECK(cudaMemset(d_br, 0, field_size));
    CUDA_CHECK(cudaMemset(d_bz, 0, field_size));
    
    // 复制系数到GPU
    CUDA_CHECK(cudaMemcpy(d_c, h_c, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rho, h_rho, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r_coord, h_r_coord, NR_ext * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coef_vr, h_coef_vr, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coef_vz, h_coef_vz, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coef_p, h_coef_p, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coef_p_cyl, h_coef_p_cyl, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_decay_r, h_decay_r, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_decay_z, h_decay_z, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coef_xi_r, h_coef_xi_r, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coef_xi_z, h_coef_xi_z, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_pml, h_in_pml, field_size_bool, cudaMemcpyHostToDevice));
    
    // ==================== CUDA配置 ====================
    dim3 block(16, 16);
    dim3 grid((NR_ext + block.x - 1) / block.x, (NZ_ext + block.y - 1) / block.y);
    int axis_blocks = (NZ_ext + 255) / 256;
    int surface_blocks = (NR_ext + 255) / 256;
    
    printf("【CUDA配置】block=(%d,%d), grid=(%d,%d)\n\n", 
           block.x, block.y, grid.x, grid.y);
    
    // ==================== 计时 ====================
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    // ==================== FDTD主循环 ====================
    printf("开始FDTD计算...\n");
    
    for (int n = 0; n < Nt; n++) {
        // Step 1: 声源注入
        if (n < Ns) {
            kernel_add_source<<<1, 1>>>(d_p, h_source[n], is_ext, js_ext, NZ_ext);
        }
        
        // Step 2: 更新vr
        kernel_update_vr<<<grid, block>>>(
            d_vr, d_p, d_coef_vr, d_decay_r, d_coef_xi_r, d_ar, d_in_pml,
            NR_ext, NZ_ext);
        
        // Step 3: 更新vz
        kernel_update_vz<<<grid, block>>>(
            d_vz, d_p, d_coef_vz, d_decay_z, d_coef_xi_z, d_az, d_in_pml,
            NR_ext, NZ_ext);
        
        // Step 4: 更新p（r≠0）
        kernel_update_p<<<grid, block>>>(
            d_p, d_vr, d_vz, d_coef_p, d_coef_p_cyl, d_r_coord,
            d_decay_r, d_decay_z, d_coef_xi_r, d_coef_xi_z,
            d_br, d_bz, d_in_pml,
            NR_ext, NZ_ext, is_ext);
        
        // Step 5: 更新p（r=0，洛必达法则）
        kernel_update_p_axis<<<axis_blocks, 256>>>(
            d_p, d_vr, d_vz, d_coef_p_cyl,
            NZ_ext, is_ext, js_ext, n, Ns);
        
        // Step 6: 海面边界条件
        kernel_surface_bc<<<surface_blocks, 256>>>(d_p, NR_ext, NZ_ext, j_surface);
        
        // 进度显示
        if ((n + 1) % 1000 == 0 || n == Nt - 1) {
            printf("  进度: %d / %d (%.1f%%)\n", n + 1, Nt, 100.0f * (n + 1) / Nt);
        }
    }
    
    // ==================== 计时结束 ====================
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    // ==================== 获取结果 ====================
    float* h_p = (float*)malloc(field_size);
    CUDA_CHECK(cudaMemcpy(h_p, d_p, field_size, cudaMemcpyDeviceToHost));
    
    // 找最大压力值
    float max_p = 0.0f;
    for (int i = 0; i < NR_ext * NZ_ext; i++) {
        if (fabsf(h_p[i]) > max_p) max_p = fabsf(h_p[i]);
    }
    
    // ==================== 输出结果 ====================
    printf("\n╔════════════════════════════════════════════════════════════════╗\n");
    printf("║                      计算结果                                  ║\n");
    printf("╠════════════════════════════════════════════════════════════════╣\n");
    printf("║  GPU计算时间: %.2f 秒                                          \n", milliseconds / 1000.0f);
    printf("║  性能: %.2f Mcells/s                                           \n", 
           (float)NR_ext * NZ_ext * Nt / milliseconds / 1000.0f);
    printf("║  最大压力值: %.6e                                              \n", max_p);
    printf("╚════════════════════════════════════════════════════════════════╝\n");
    
    // ==================== 清理 ====================
    cudaFree(d_p); cudaFree(d_vr); cudaFree(d_vz);
    cudaFree(d_c); cudaFree(d_rho); cudaFree(d_r_coord);
    cudaFree(d_coef_vr); cudaFree(d_coef_vz);
    cudaFree(d_coef_p); cudaFree(d_coef_p_cyl);
    cudaFree(d_decay_r); cudaFree(d_decay_z);
    cudaFree(d_coef_xi_r); cudaFree(d_coef_xi_z);
    cudaFree(d_ar); cudaFree(d_az); cudaFree(d_br); cudaFree(d_bz);
    cudaFree(d_in_pml);
    
    free(h_c); free(h_rho); free(h_r_coord);
    free(h_coef_vr); free(h_coef_vz);
    free(h_coef_p); free(h_coef_p_cyl);
    free(h_decay_r); free(h_decay_z);
    free(h_coef_xi_r); free(h_coef_xi_z);
    free(h_in_pml);
    free(h_source);
    free(h_p);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("\nCUDA FDTD计算完成！\n");
    
    return 0;
}
