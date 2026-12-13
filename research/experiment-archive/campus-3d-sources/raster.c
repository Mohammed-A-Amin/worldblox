#include <math.h>
void raster(float *out, int width,int height, float xmin,float ymin,
            float *p,int *f,int n) {
 for(int i=0;i<n;i++){
 float *a=p+3*f[4*i],*b=p+3*f[4*i+1],*c=p+3*f[4*i+2];
 float x=a[0],y=a[1], dx1=b[0]-x,dy1=b[1]-y,dx2=c[0]-x,dy2=c[1]-y,d=dx1*dy2-dx2*dy1;
 if(fabs(d)<0.000001)continue;
 int l=fmax(0,ceil(fmin(x,fmin(b[0],c[0]))-xmin-0.5)),r=fmin(width-1,floor(fmax(x,fmax(b[0],c[0]))-xmin-0.5));
 int bot=fmax(0,ceil(fmin(y,fmin(b[1],c[1]))-ymin-0.5)),top=fmin(height-1,floor(fmax(y,fmax(b[1],c[1]))-ymin-0.5));
 for(int j=bot;j<=top;j++)for(int k=l;k<=r;k++){
  float u=k+xmin+.5-x,v=j+ymin+.5-y,s=(u*dy2-v*dx2)/d,t=(dx1*v-dy1*u)/d;
  if(s>=-1e-5&&t>=-1e-5&&s+t<=1.00001){
    int ix=j*width+k; float z=a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]);if(z>out[ix])out[ix]=z;
  }
 }
 }
}
