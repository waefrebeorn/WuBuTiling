/* thread_ab.c -- how far does the packed kernel scale, and where does it stop?
 *
 * The brain engine taught the same lesson on the same laptop: this is 8 P-cores + 8 E-cores +
 * HT for 24 logical CPUs, and every extra thread past the performance cores is contention, not
 * throughput. This measures it instead of assuming it.
 */
#include "wubu_tiling.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static int g_nt = 0, g_kt = 0;
static double bench_mode(int m,int th,int mode,const float*a,const float*b,float*c,int reps);
static double bench(int m,int th,const float*a,const float*b,float*c,int reps){
    return bench_mode(m,th,WUBU_LOOP_PACKED_MT,a,b,c,reps);
}
static double bench_mode(int m,int th,int mode,const float*a,const float*b,float*c,int reps){
    wubu_tile_cfg g={8,128,64,WUBU_ORDER_ROW,(wubu_loop_order)mode};
    if (g_nt > 0) g.nt = g_nt;
    if (g_kt > 0) g.kt = g_kt;
#if defined(_OPENMP)
    omp_set_num_threads(th);
#endif
    wubu_tiling*t=wubu_tiling_new(m,m,m,&g); if(!t) return 0;
    wubu_tiling_run(t,a,b,c);
    double t0=now_s(); for(int r=0;r<reps;r++) wubu_tiling_run(t,a,b,c); double dt=now_s()-t0;
    wubu_tiling_free(t);
    return dt>0?2.0*m*m*m*reps/dt/1e9:0;
}
int main(int argc, char **argv){
    /* one size, one thread count: used by the MKL calibration so both sides are measured in the
     * same thermal window instead of minutes apart on a shared laptop. */
    if (argc >= 3) {
        const int s = atoi(argv[1]), th = atoi(argv[2]);
        float *a=malloc((size_t)s*s*4), *b=malloc((size_t)s*s*4), *c=malloc((size_t)s*s*4);
        if(!a||!b||!c) return 1;
        for(size_t i=0;i<(size_t)s*s;i++){a[i]=(float)((int)(i*2654435761u%2001)-1000)/1000.0f;b[i]=(float)((int)(i*40503u%2001)-1000)/1000.0f;}
        const int mode = (argc >= 4) ? atoi(argv[3]) : WUBU_LOOP_PACKED_MT;
        if (argc >= 5) g_nt = atoi(argv[4]);
        if (argc >= 6) g_kt = atoi(argv[5]);
        double best=0; for(int t=0;t<3;t++){double g=bench_mode(s,th,mode,a,b,c,s>=2048?1:2); if(g>best)best=g;}
        printf("%.2f\n", best);
        return 0;
    }
    int sizes[]={512,1024,2048}, ths[]={1,2,4,8,16,24};
    printf("%-6s", "size"); for(size_t q=0;q<sizeof ths/sizeof*ths;q++) printf("%9d",ths[q]); printf("\n");
    for(int si=0;si<3;si++){
        int s=sizes[si];
        float*a=malloc((size_t)s*s*4),*b=malloc((size_t)s*s*4),*c=malloc((size_t)s*s*4);
        if(!a||!b||!c) return 1;
        for(size_t i=0;i<(size_t)s*s;i++){a[i]=(float)((int)(i*2654435761u%2001)-1000)/1000.0f;b[i]=(float)((int)(i*40503u%2001)-1000)/1000.0f;}
        int reps=s>=2048?1:2;
        printf("%-6d",s);
        for(size_t q=0;q<sizeof ths/sizeof*ths;q++){
            /* best of three: this box is shared, so a single run can be off by 30% */
            double best=0; for(int trial=0;trial<3;trial++){ double g=bench(s,ths[q],a,b,c,reps); if(g>best) best=g; }
            printf("%9.1f",best);
        }
        printf("   GFLOPS\n");
        free(a);free(b);free(c);
    }
    return 0;
}
