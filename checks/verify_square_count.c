/* independent count: n in [a, b) with n odd and coprime to every odd prime <= 379,
   where n^2 ranges over [10^25, 1.23*10^25): a = ceil(sqrt(1e25)), b = ceil(sqrt(1.23e25)) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
typedef unsigned long long u64; typedef unsigned __int128 u128;
static u64 isqrt_ceil(u128 x){ u64 r=(u64)__builtin_sqrtl((long double)x); while((u128)r*r<x) r++; while(r&&(u128)(r-1)*(r-1)>=x) r--; return r; }
int main(void){
  u128 LO=(u128)10000000000000ULL*1000000000000ULL, HI=(u128)12300000000000ULL*1000000000000ULL;
  u64 a=isqrt_ceil(LO), b=isqrt_ceil(HI);
  int P[100],np=0; for(int c=3;c<=379;c+=2){int ok=1;for(int d=3;d*d<=c;d+=2)if(c%d==0){ok=0;break;} if(ok)P[np++]=c;}
  printf("a=%llu b=%llu primes=%d (3..%d)\n",a,b,np,P[np-1]);
  const u64 SEG=1ull<<24; u64 total=0;
  #pragma omp parallel reduction(+:total)
  { unsigned char *s=malloc(SEG);
    #pragma omp for schedule(dynamic,1)
    for(u64 lo=a; lo<b; lo+=SEG){ u64 len = b-lo<SEG? b-lo:SEG; memset(s,1,len);
      for(u64 i=(lo&1)?1:0;i<len;i+=2) s[i]=0;        /* even n */
      for(int k=0;k<np;k++){u64 p=P[k]; u64 st=(p-lo%p)%p; for(u64 i=st;i<len;i+=p) s[i]=0;}
      u64 c=0; for(u64 i=0;i<len;i++) c+=s[i]; total+=c; }
    free(s); }
  printf("count=%llu\n",total); return 0; }
