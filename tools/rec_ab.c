/* rec_ab.c -- cache-oblivious recursion against the best flat tiling, same kernel.
 *
 * The flat sweep can only reorder a fixed tile grid; the recursive path chooses its own
 * block structure by halving the largest dimension. If the SFC literature is right, the
 * recursion should hold up across sizes without a per-size tile table -- that is the claim
 * this program tests, by running both at four sizes with the leaf as the only knob.
 *
 *   ./rec_ab [max_size]
 */
#include "wubu_tiling.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}

static double bench(int m,int n,int k,const wubu_tile_cfg *cfg,
                    const float *a,const float *b,float *c,int reps);

/* A small but honest per-size search: the flat path is allowed to pick its own winner at
 * every size, so recursion is compared against the best flat configuration rather than
 * against whichever shape happened to win somewhere else. */
static double search_flat(int m,int n,int k,const float *a,const float *b,float *c,int reps,
                          wubu_tile_cfg *out)
{
    static const int mt[]={16,32,64,128}, nt[]={32,64,128}, kt[]={16,32};
    double best=0.0;
    for(size_t i=0;i<sizeof mt/sizeof *mt;i++)
      for(size_t j=0;j<sizeof nt/sizeof *nt;j++)
        for(size_t q=0;q<sizeof kt/sizeof *kt;q++)
          for(int o=0;o<2;o++){
            wubu_tile_cfg cfg={mt[i],nt[j],kt[q],(wubu_tile_order)o,WUBU_LOOP_K_OUTER};
            double g=bench(m,n,k,&cfg,a,b,c,reps);
            if(g>best){best=g;*out=cfg;}
          }
    return best;
}

static double bench(int m,int n,int k,const wubu_tile_cfg *cfg,
                    const float *a,const float *b,float *c,int reps){
    wubu_tiling *t = wubu_tiling_new(m,n,k,cfg);
    if(!t) return 0.0;
    wubu_tiling_run(t,a,b,c);
    double t0=now_s();
    for(int r=0;r<reps;r++) wubu_tiling_run(t,a,b,c);
    double dt=now_s()-t0;
    wubu_tiling_free(t);
    return dt>0 ? 2.0*m*n*k*reps/dt/1e9 : 0.0;
}

int main(int argc,char**argv){
    const int maxsize = argc>1?atoi(argv[1]):1024;
    int sizes[] = {256,512,1024,2048};
    printf("%-6s %-16s %8s %14s %8s %8s\n","size","flat winner","GFLOPS","recursive","GFLOPS","rec/flat");
    for(size_t si=0; si<sizeof sizes/sizeof *sizes; si++){
        const int s=sizes[si];
        if(s>maxsize) break;
        const size_t na=(size_t)s*s, nb=(size_t)s*s, nc=(size_t)s*s;
        float *a=malloc(na*sizeof(float)),*b=malloc(nb*sizeof(float)),*c=malloc(nc*sizeof(float));
        if(!a||!b||!c) return 1;
        for(size_t i=0;i<na;i++) a[i]=(float)((int)(i*2654435761u)%2001-1000)/1000.0f;
        for(size_t i=0;i<nb;i++) b[i]=(float)((int)(i*40503u)%2001-1000)/1000.0f;
        const int reps = s>=2048?1:(s>=1024?2:4);
        wubu_tile_cfg flat_best = { 32, 128, 16, WUBU_ORDER_ROW, WUBU_LOOP_K_OUTER };
        const double gf = search_flat(s,s,s,a,b,c,reps,&flat_best);
        double best_rec=0; int best_leaf=0;
        for(int leaf=8; leaf<=64; leaf*=2){
            wubu_tile_cfg rc = { leaf, leaf, leaf, WUBU_ORDER_ROW, WUBU_LOOP_RECURSIVE };
            double g = bench(s,s,s,&rc,a,b,c,reps);
            if(g>best_rec){best_rec=g;best_leaf=leaf;}
        }
        printf("%-6d %5d,%3d,%2d,%s %8.2f %14.2f %8.2f %8.2f  (leaf %d)\n",
               s, flat_best.mt, flat_best.nt, flat_best.kt,
               flat_best.order==WUBU_ORDER_Z?"z":"row",
               gf, gf, best_rec, best_rec>0?best_rec/gf:0.0, best_leaf);
        free(a);free(b);free(c);
    }
    return 0;
}
