#include <math.h>
// rasterise triangles with K attributes; z = attribute zi used for depth test when zi>=0 (smaller wins)
void ras(int nt,const float*xy,const float*at,int K,int zi,int W,int H,float*out,float*zb,unsigned char*m){
 for(int t=0;t<nt;t++){const float*p=xy+6*t,*a=at+3*K*t;float x0=p[0],y0=p[1],x1=p[2],y1=p[3],x2=p[4],y2=p[5];
  float d=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);if(fabsf(d)<1e-9)continue;
  int ax=fmaxf(0,floorf(fminf(x0,fminf(x1,x2))-.5)),bx=fminf(W-1,ceilf(fmaxf(x0,fmaxf(x1,x2)))),ay=fmaxf(0,floorf(fminf(y0,fminf(y1,y2))-.5)),by=fminf(H-1,ceilf(fmaxf(y0,fmaxf(y1,y2))));
  for(int y=ay;y<=by;y++)for(int x=ax;x<=bx;x++){float u=x+.5f-x0,v=y+.5f-y0,b1=(u*(y2-y0)-v*(x2-x0))/d,b2=(v*(x1-x0)-u*(y1-y0))/d,b0=1-b1-b2;
   if(b0<-1e-4||b1<-1e-4||b2<-1e-4)continue;long i=(long)y*W+x;
   if(zi>=0){float z=b0*a[zi]+b1*a[K+zi]+b2*a[2*K+zi];if(z>=zb[i])continue;zb[i]=z;}
   m[i]=1;if(out)for(int k=0;k<K;k++)out[i*K+k]=b0*a[k]+b1*a[K+k]+b2*a[2*K+k];}}}
