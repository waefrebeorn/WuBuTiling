/* micro_ab.c -- does the AVX2 microkernel change the answer, or only the constant?
 *
 * Scalar baseline is the configuration that won the flat sweep (16x128x16, row, k-outer).
 * The microkernel is swept over its own (nt, kt) because a register-blocked nest has different
 * cache needs than a scalar one.
 */
#include "wubu_tiling.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static double bench(int m,const wubu_tile_cfg*c,const float*a,const float*b,float*cr,int reps){
    wubu_tiling*t=wubu_tiling_new(m,m,m,c); if(!t) return 0;
    wubu_tiling_run(t,a,b,cr);
    double t0=now_s(); for(int r=0;r<reps;r++) wubu_tiling_run(t,a,b,cr); double dt=now_s()-t0;
    wubu_tiling_free(t);
    return dt>0?2.0*m*m*m*reps/dt/1e9:0;
}
int main(void){
    int sizes[]={512,1024,2048};
    printf("%-6s %-22s %8s %-18s %8s %7s\n","size","scalar winner","GFLOPS","micro winner","GFLOPS","ratio");
    for(int si=0;si<3;si++){
        int s=sizes[si];
        float*a=malloc((size_t)s*s*4),*b=malloc((size_t)s*s*4),*c=malloc((size_t)s*s*4);
        if(!a||!b||!c) return 1;
        for(size_t i=0;i<(size_t)s*s;i++){a[i]=(float)((int)(i*2654435761u%2001)-1000)/1000.0f;b[i]=(float)((int)(i*40503u%2001)-1000)/1000.0f;}
        int reps = s>=2048?1:(s>=1024?2:4);
        wubu_tile_cfg sc={16,128,16,WUBU_ORDER_ROW,WUBU_LOOP_K_OUTER};
        double gs=bench(s,&sc,a,b,c,reps);
        double gm=0; int wnt=0,wkt=0;
        int nts[]={64,128,256,512}, kts[]={16,32,64,128};
        for(int q=0;q<4;q++)for(int p=0;p<4;p++){
            wubu_tile_cfg mc={8,nts[q],kts[p],WUBU_ORDER_ROW,WUBU_LOOP_MICRO};
            double g=bench(s,&mc,a,b,c,reps);
            if(g>gm){gm=g;wnt=nts[q];wkt=kts[p];}
        }
        /* same micro config, but the tile grid walked in Z order */
        wubu_tile_cfg mz={8,wnt,wkt,WUBU_ORDER_Z,WUBU_LOOP_MICRO};
        double gz=bench(s,&mz,a,b,c,reps);
        printf("%-6d %-22s %8.2f %-18s %8.2f %6.2fx  (z-order %.2f, z/row %.3f)\n",s,
               "16x128x16 row k",gs,"",gm,gm>0?gm/gs:0,gz,gm>0?gz/gm:0);
        /* packed path over the same column-panel widths */
        double gp=0; int pnt=0;
        for(int q=0;q<4;q++){
            wubu_tile_cfg pc={8,nts[q],64,WUBU_ORDER_ROW,WUBU_LOOP_PACKED};
            double g=bench(s,&pc,a,b,c,reps);
            if(g>gp){gp=g;pnt=nts[q];}
        }
        printf("       micro nt=%d kt=%d   packed nt=%d -> %.2f GFLOPS (packed/micro %.2fx)\n",
               wnt,wkt,pnt,gp,gm>0?gp/gm:0);
        free(a);free(b);free(c);
    }
    return 0;
}
