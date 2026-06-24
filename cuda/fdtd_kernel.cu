/*
 * ============================================================================
 *  基于CUDA的柱坐标系高阶有限差分声场预报
 *  
 *  作者: [你的名字]
 *  日期: 2026年1月
 *  
 *  功能: 实现柱坐标系下的FDTD声场计算，支持任意偶数阶空间差分
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// ============================================================================
// 常量定义
// ============================================================================
#define PI 3.14159265358979323846

// 差分系数存储在常量内存中（访问速度快）
__constant__ float d_coef[5];  // 最多10阶，5个系数
__constant__ int d_num_coef;   // 系数个数
__constant__ float d_dt;       // 时间步长
__constant__ float d_dr;       // r方向网格步长
__constant__ float d_dz;       // z方向网格步长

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
// CUDA Kernel: 更新速度场 vr (r方向速度)
// ============================================================================
__global__ void update_vr_kernel(
    float* vr,           // r方向速度
    const float* p,      // 压力场
    const float* rho,    // 密度
    int NR, int NZ,      // 网格尺寸
    int pad              // 边界填充
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + pad;
    int j = blockIdx.y * blockDim.y + threadIdx.y + pad;
    
    if (i < NR - pad && j < NZ - pad) {
        int idx = i * NZ + j;
        
        // 计算 dp/dr (高阶差分)
        float dp_dr = 0.0f;
        for (int k = 0; k < d_num_coef; k++) {
            int idx_p = (i + k + 1) * NZ + j;
            int idx_m = (i - k) * NZ + j;
            dp_dr += d_coef[k] * (p[idx_p] - p[idx_m]);
        }
        dp_dr /= d_dr;
        
        // 更新vr: vr = vr - dt/rho * dp/dr
        float rho_avg = 0.5f * (rho[idx] + rho[(i+1)*NZ + j]);
        vr[idx] -= d_dt / rho_avg * dp_dr;
    }
}

// ============================================================================
// CUDA Kernel: 更新速度场 vz (z方向速度)
// ============================================================================
__global__ void update_vz_kernel(
    float* vz,           // z方向速度
    const float* p,      // 压力场
    const float* rho,    // 密度
    int NR, int NZ,      // 网格尺寸
    int pad              // 边界填充
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + pad;
    int j = blockIdx.y * blockDim.y + threadIdx.y + pad;
    
    if (i < NR - pad && j < NZ - pad) {
        int idx = i * NZ + j;
        
        // 计算 dp/dz (高阶差分)
        float dp_dz = 0.0f;
        for (int k = 0; k < d_num_coef; k++) {
            int idx_p = i * NZ + (j + k + 1);
            int idx_m = i * NZ + (j - k);
            dp_dz += d_coef[k] * (p[idx_p] - p[idx_m]);
        }
        dp_dz /= d_dz;
        
        // 更新vz: vz = vz - dt/rho * dp/dz
        float rho_avg = 0.5f * (rho[idx] + rho[i*NZ + j + 1]);
        vz[idx] -= d_dt / rho_avg * dp_dz;
    }
}

// ============================================================================
// CUDA Kernel: 更新压力场 p (柱坐标系，r≠0区域)
// ============================================================================
__global__ void update_p_kernel(
    float* p,            // 压力场
    const float* vr,     // r方向速度
    const float* vz,     // z方向速度
    const float* c,      // 声速
    const float* rho,    // 密度
    const float* r_coord,// r坐标数组
    int NR, int NZ,      // 网格尺寸
    int pad,             // 边界填充
    int i_axis           // r=0的索引位置
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + pad;
    int j = blockIdx.y * blockDim.y + threadIdx.y + pad;
    
    // 跳过r=0的点（单独处理）
    if (i == i_axis) return;
    
    if (i < NR - pad && j < NZ - pad) {
        int idx = i * NZ + j;
        float r = r_coord[i];
        
        // 计算 dvr/dr (高阶差分)
        float dvr_dr = 0.0f;
        for (int k = 0; k < d_num_coef; k++) {
            int idx_p = (i + k) * NZ + j;
            int idx_m = (i - k - 1) * NZ + j;
            dvr_dr += d_coef[k] * (vr[idx_p] - vr[idx_m]);
        }
        dvr_dr /= d_dr;
        
        // 计算 dvz/dz (高阶差分)
        float dvz_dz = 0.0f;
        for (int k = 0; k < d_num_coef; k++) {
            int idx_p = i * NZ + (j + k);
            int idx_m = i * NZ + (j - k - 1);
            dvz_dz += d_coef[k] * (vz[idx_p] - vz[idx_m]);
        }
        dvz_dz /= d_dz;
        
        // 计算 vr/r (柱坐标系特有项)
        float vr_avg = 0.5f * (vr[(i-1)*NZ + j] + vr[idx]);
        float vr_over_r = vr_avg / r;
        
        // 更新压力: p = p - rho*c^2*dt * (dvr/dr + vr/r + dvz/dz)
        float c_val = c[idx];
        float rho_val = rho[idx];
        float coef_p = rho_val * c_val * c_val * d_dt;
        
        p[idx] -= coef_p * (dvr_dr + vr_over_r + dvz_dz);
    }
}

// ============================================================================
// CUDA Kernel: 更新压力场 p (r=0处，使用洛必达法则)
// ============================================================================
__global__ void update_p_axis_kernel(
    float* p,            // 压力场
    const float* vr,     // r方向速度
    const float* vz,     // z方向速度
    const float* c,      // 声速
    const float* rho,    // 密度
    int NR, int NZ,      // 网格尺寸
    int pad,             // 边界填充
    int i_axis           // r=0的索引位置
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + pad;
    
    if (j < NZ - pad) {
        int idx = i_axis * NZ + j;
        
        // r=0处使用洛必达法则: lim(vr/r) = dvr/dr
        // 所以柱坐标项变为 2*dvr/dr
        
        // 计算 dvr/dr
        float dvr_dr = 0.0f;
        for (int k = 0; k < d_num_coef; k++) {
            int idx_p = (i_axis + k) * NZ + j;
            int idx_m = (i_axis - k - 1) * NZ + j;
            dvr_dr += d_coef[k] * (vr[idx_p] - vr[idx_m]);
        }
        dvr_dr /= d_dr;
        
        // 计算 dvz/dz
        float dvz_dz = 0.0f;
        for (int k = 0; k < d_num_coef; k++) {
            int idx_p = i_axis * NZ + (j + k);
            int idx_m = i_axis * NZ + (j - k - 1);
            dvz_dz += d_coef[k] * (vz[idx_p] - vz[idx_m]);
        }
        dvz_dz /= d_dz;
        
        // r=0处: p = p - rho*c^2*dt * (2*dvr/dr + dvz/dz)
        float c_val = c[idx];
        float rho_val = rho[idx];
        float coef_p = rho_val * c_val * c_val * d_dt;
        
        p[idx] -= coef_p * (2.0f * dvr_dr + dvz_dz);
    }
}

// ============================================================================
// CUDA Kernel: 添加声源
// ============================================================================
__global__ void add_source_kernel(
    float* p,            // 压力场
    float source_val,    // 声源值
    int source_i,        // 声源r索引
    int source_j,        // 声源z索引
    int NZ               // z方向网格数
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int idx = source_i * NZ + source_j;
        p[idx] += source_val;
    }
}

// ============================================================================
// CUDA Kernel: PML吸收边界 (简化版)
// ============================================================================
__global__ void apply_pml_kernel(
    float* p,
    float* vr,
    float* vz,
    const float* pml_coef_r,  // PML衰减系数(r方向)
    const float* pml_coef_z,  // PML衰减系数(z方向)
    int NR, int NZ,
    int pml_layers
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i < NR && j < NZ) {
        int idx = i * NZ + j;
        
        // 应用PML衰减
        float decay = pml_coef_r[i] * pml_coef_z[j];
        p[idx] *= decay;
        vr[idx] *= decay;
        vz[idx] *= decay;
    }
}

// ============================================================================
// 主机端接口函数
// ============================================================================

// 结构体：存储所有GPU数据指针
typedef struct {
    float *d_p;          // 压力场
    float *d_vr;         // r方向速度
    float *d_vz;         // z方向速度
    float *d_c;          // 声速
    float *d_rho;        // 密度
    float *d_r_coord;    // r坐标
    float *d_pml_r;      // PML系数r
    float *d_pml_z;      // PML系数z
    float *d_source;     // 声源波形
    
    int NR, NZ;          // 网格尺寸
    int pad;             // 边界填充
    int i_axis;          // r=0索引
    int source_i, source_j; // 声源位置
    int Nt;              // 时间步数
    int Ns;              // 声源步数
    
    dim3 block_size;     // CUDA block尺寸
    dim3 grid_size;      // CUDA grid尺寸
} FDTD_Data;

// 初始化CUDA环境
extern "C" void fdtd_init(
    FDTD_Data* data,
    int NR, int NZ,
    int spatial_order,
    float dt, float dr, float dz,
    float* h_c, float* h_rho,
    float* h_r_coord,
    float* h_pml_r, float* h_pml_z,
    float* h_source, int Ns,
    int source_i, int source_j,
    int Nt
) {
    // 保存参数
    data->NR = NR;
    data->NZ = NZ;
    data->pad = spatial_order / 2;
    data->i_axis = NR / 2;  // 假设r=0在中间
    data->source_i = source_i;
    data->source_j = source_j;
    data->Nt = Nt;
    data->Ns = Ns;
    
    // 设置差分系数
    float coef[5];
    int num_coef;
    
    switch(spatial_order) {
        case 2:
            coef[0] = 1.0f;
            num_coef = 1;
            break;
        case 4:
            coef[0] = 9.0f/8.0f;
            coef[1] = -1.0f/24.0f;
            num_coef = 2;
            break;
        case 6:
            coef[0] = 75.0f/64.0f;
            coef[1] = -25.0f/384.0f;
            coef[2] = 3.0f/640.0f;
            num_coef = 3;
            break;
        case 8:
            coef[0] = 1225.0f/1024.0f;
            coef[1] = -245.0f/3072.0f;
            coef[2] = 49.0f/5120.0f;
            coef[3] = -5.0f/7168.0f;
            num_coef = 4;
            break;
        case 10:
            coef[0] = 1.21124f;
            coef[1] = -0.0897217f;
            coef[2] = 0.0138428f;
            coef[3] = -0.00176566f;
            coef[4] = 0.000218478f;
            num_coef = 5;
            break;
        default:
            fprintf(stderr, "Unsupported spatial order: %d\n", spatial_order);
            exit(1);
    }
    
    // 复制常量到GPU
    CUDA_CHECK(cudaMemcpyToSymbol(d_coef, coef, num_coef * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_num_coef, &num_coef, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dt, &dt, sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dr, &dr, sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dz, &dz, sizeof(float)));
    
    // 分配GPU内存
    size_t field_size = NR * NZ * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&data->d_p, field_size));
    CUDA_CHECK(cudaMalloc(&data->d_vr, field_size));
    CUDA_CHECK(cudaMalloc(&data->d_vz, field_size));
    CUDA_CHECK(cudaMalloc(&data->d_c, field_size));
    CUDA_CHECK(cudaMalloc(&data->d_rho, field_size));
    CUDA_CHECK(cudaMalloc(&data->d_r_coord, NR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&data->d_pml_r, NR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&data->d_pml_z, NZ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&data->d_source, Ns * sizeof(float)));
    
    // 初始化场为0
    CUDA_CHECK(cudaMemset(data->d_p, 0, field_size));
    CUDA_CHECK(cudaMemset(data->d_vr, 0, field_size));
    CUDA_CHECK(cudaMemset(data->d_vz, 0, field_size));
    
    // 复制介质参数到GPU
    CUDA_CHECK(cudaMemcpy(data->d_c, h_c, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(data->d_rho, h_rho, field_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(data->d_r_coord, h_r_coord, NR * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(data->d_pml_r, h_pml_r, NR * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(data->d_pml_z, h_pml_z, NZ * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(data->d_source, h_source, Ns * sizeof(float), cudaMemcpyHostToDevice));
    
    // 设置CUDA执行配置
    data->block_size = dim3(16, 16);
    data->grid_size = dim3(
        (NR + data->block_size.x - 1) / data->block_size.x,
        (NZ + data->block_size.y - 1) / data->block_size.y
    );
    
    printf("CUDA FDTD Initialized:\n");
    printf("  Grid: %d x %d\n", NR, NZ);
    printf("  Spatial Order: %d\n", spatial_order);
    printf("  Block Size: %d x %d\n", data->block_size.x, data->block_size.y);
    printf("  Grid Size: %d x %d\n", data->grid_size.x, data->grid_size.y);
}

// 执行一个时间步
extern "C" void fdtd_step(FDTD_Data* data, int n, float* h_source) {
    // 1. 添加声源
    if (n < data->Ns) {
        add_source_kernel<<<1, 1>>>(
            data->d_p, h_source[n],
            data->source_i, data->source_j, data->NZ
        );
    }
    
    // 2. 更新vr
    update_vr_kernel<<<data->grid_size, data->block_size>>>(
        data->d_vr, data->d_p, data->d_rho,
        data->NR, data->NZ, data->pad
    );
    
    // 3. 更新vz
    update_vz_kernel<<<data->grid_size, data->block_size>>>(
        data->d_vz, data->d_p, data->d_rho,
        data->NR, data->NZ, data->pad
    );
    
    // 4. 更新p (r≠0)
    update_p_kernel<<<data->grid_size, data->block_size>>>(
        data->d_p, data->d_vr, data->d_vz,
        data->d_c, data->d_rho, data->d_r_coord,
        data->NR, data->NZ, data->pad, data->i_axis
    );
    
    // 5. 更新p (r=0，洛必达法则)
    int axis_blocks = (data->NZ + 255) / 256;
    update_p_axis_kernel<<<axis_blocks, 256>>>(
        data->d_p, data->d_vr, data->d_vz,
        data->d_c, data->d_rho,
        data->NR, data->NZ, data->pad, data->i_axis
    );
    
    // 6. 应用PML边界
    apply_pml_kernel<<<data->grid_size, data->block_size>>>(
        data->d_p, data->d_vr, data->d_vz,
        data->d_pml_r, data->d_pml_z,
        data->NR, data->NZ, 40
    );
}

// 获取压力场数据
extern "C" void fdtd_get_pressure(FDTD_Data* data, float* h_p) {
    size_t field_size = data->NR * data->NZ * sizeof(float);
    CUDA_CHECK(cudaMemcpy(h_p, data->d_p, field_size, cudaMemcpyDeviceToHost));
}

// 清理资源
extern "C" void fdtd_cleanup(FDTD_Data* data) {
    cudaFree(data->d_p);
    cudaFree(data->d_vr);
    cudaFree(data->d_vz);
    cudaFree(data->d_c);
    cudaFree(data->d_rho);
    cudaFree(data->d_r_coord);
    cudaFree(data->d_pml_r);
    cudaFree(data->d_pml_z);
    cudaFree(data->d_source);
    
    printf("CUDA FDTD resources cleaned up.\n");
}

// ============================================================================
// 主函数 (独立测试用)
// ============================================================================
#ifdef BUILD_STANDALONE

int main() {
    printf("CUDA Cylindrical FDTD - Standalone Test\n");
    printf("========================================\n");
    
    // 测试参数
    int NR = 512;
    int NZ = 256;
    int Nt = 1000;
    int spatial_order = 4;
    float dr = 1.0f;
    float dz = 1.0f;
    float dt = 0.0001f;
    
    // 分配主机内存
    float *h_c = (float*)malloc(NR * NZ * sizeof(float));
    float *h_rho = (float*)malloc(NR * NZ * sizeof(float));
    float *h_r_coord = (float*)malloc(NR * sizeof(float));
    float *h_pml_r = (float*)malloc(NR * sizeof(float));
    float *h_pml_z = (float*)malloc(NZ * sizeof(float));
    float *h_p = (float*)malloc(NR * NZ * sizeof(float));
    
    int Ns = 100;
    float *h_source = (float*)malloc(Ns * sizeof(float));
    
    // 初始化数据
    for (int i = 0; i < NR; i++) {
        h_r_coord[i] = (i - NR/2) * dr;
        h_pml_r[i] = 1.0f;  // 简化
    }
    for (int j = 0; j < NZ; j++) {
        h_pml_z[j] = 1.0f;  // 简化
    }
    for (int i = 0; i < NR * NZ; i++) {
        h_c[i] = 1500.0f;   // 声速
        h_rho[i] = 1000.0f; // 密度
    }
    for (int n = 0; n < Ns; n++) {
        float t = n * dt;
        float f0 = 30.0f;
        h_source[n] = sinf(2.0f * PI * f0 * t);
    }
    
    // 初始化CUDA
    FDTD_Data data;
    fdtd_init(&data, NR, NZ, spatial_order, dt, dr, dz,
              h_c, h_rho, h_r_coord, h_pml_r, h_pml_z,
              h_source, Ns, NR/2, NZ/4, Nt);
    
    // 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    
    // 时间循环
    for (int n = 0; n < Nt; n++) {
        fdtd_step(&data, n, h_source);
        
        if (n % 100 == 0) {
            printf("\rStep %d / %d", n, Nt);
            fflush(stdout);
        }
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    printf("\n\nComputation completed!\n");
    printf("Time: %.2f ms (%.2f s)\n", milliseconds, milliseconds/1000.0f);
    printf("Performance: %.2f Mcells/s\n", 
           (float)NR * NZ * Nt / milliseconds / 1000.0f);
    
    // 获取结果
    fdtd_get_pressure(&data, h_p);
    
    // 清理
    fdtd_cleanup(&data);
    
    free(h_c);
    free(h_rho);
    free(h_r_coord);
    free(h_pml_r);
    free(h_pml_z);
    free(h_p);
    free(h_source);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}

#endif // BUILD_STANDALONE
