# a compute shader big enough that the driver takes seconds: N distinct statements over a buffer
import sys
n=int(sys.argv[1]); seed=sys.argv[2] if len(sys.argv)>2 else "0"
print("#version 450\nlayout(local_size_x=64) in;\nlayout(set=0,binding=0) buffer B { uint d[]; } b;\n%s\nvoid main(){\n  uint i=gl_GlobalInvocationID.x; uint a=b.d[i]+%su; float f=float(a);%s" % ("layout(set=0,binding=2) uniform sampler s[8];\nlayout(set=0,binding=3) uniform texture2D t;" if len(sys.argv)>3 else "", seed, " f+=textureLod(sampler2D(t,s[0]),vec2(f),0.0).x+textureLod(sampler2D(t,s[7]),vec2(f*0.5),0.0).y;" if len(sys.argv)>3 else ""))
for k in range(n):
    print("  a = (a ^ (a >> %du)) * %du + b.d[(i+%du)&1023u]; f = fract(sin(f*%d.%d+float(a&255u))*43758.5453)+float(a>>24u); if((a&%du)==0u){ a += uint(f*%d.0); } else { for(uint j=0u;j<(a&3u);j++){ a=a*1664525u+1013904223u; } }" % (1+k%13, 2654435761+k*2, k*7+1, 12+k%50, k%97, 1<<(k%16), k%31+1))
print("  b.d[i]=a+uint(f);\n}")
