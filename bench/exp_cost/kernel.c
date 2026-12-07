// What `(f32)exp((double)x)` costs against `expf(x)` per element, at the shape an activation
// runs: 4,194,304 cells, values in [-2, 2], the same order in both loops.
//
//   gcc -O2 kernel.c -o kernel -lm && taskset -c 3 ./kernel
//
// bendlang/bend#2380 has the emitted C this measures the consequence of: the C lane calls the
// double-precision exp and casts back, while the GPU lane takes the float overload.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now_ms(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
int main(void){
  size_t n = 4096u*1024u;
  float *x = aligned_alloc(64, n*4), *y = aligned_alloc(64, n*4);
  for (size_t i=0;i<n;i++) x[i] = -2.0f + 4.0f*(float)((i*2654435761u)>>8) / 16777216.0f;
  double t0=now_ms();
  for (size_t i=0;i<n;i++) y[i] = (float)exp((double)x[i]);
  double t1=now_ms();
  for (size_t i=0;i<n;i++) y[i] = expf(x[i]);
  double t2=now_ms();
  for (size_t i=0;i<n;i++) y[i] = (float)tanh((double)x[i]);
  double t3=now_ms();
  for (size_t i=0;i<n;i++) y[i] = tanhf(x[i]);
  double t4=now_ms();
  printf("4M cells: exp(double) %.1f ms (%.1f ns/cell)  expf %.1f ms (%.1f ns/cell)  ratio %.2fx\n",
    t1-t0, (t1-t0)*1e6/n, t2-t1, (t2-t1)*1e6/n, (t1-t0)/(t2-t1));
  printf("4M cells: tanh(double) %.1f ms (%.1f ns/cell)  tanhf %.1f ms (%.1f ns/cell)  ratio %.2fx\n",
    t3-t2, (t3-t2)*1e6/n, t4-t3, (t4-t3)*1e6/n, (t3-t2)/(t4-t3));
  return 0;
}
