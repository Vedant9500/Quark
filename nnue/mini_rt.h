#if defined(__AVX512BW__)||defined(__AVX512VNNI__)
#include<immintrin.h>
#endif
namespace nnue{
#ifndef NNUE_EXT_DIV
#define NNUE_EXT_DIV 4
#endif
#ifndef NNUE_THREAT_ROWS
#define NNUE_THREAT_ROWS 32
#endif
constexpr int H=NNUE_HIDDEN,L=NNUE_L1,B=NNUE_BUCKETS,NP=(2*H+31)&~31,ES=NNUE_EXT_DIV==4?2:NNUE_EXT_DIV==2?1:0,SH=NNUE_S_SHIFT+ES;
#if NNUE_THREAT_ROWS==48
constexpr int TC=6;
#else
constexpr int TC=4;
#endif
alignas(64) int8_t W[768*H],TS[TC][256][H],LW[L*NP];
alignas(64) uint16_t SQ[H];
alignas(64) int16_t BF[H],WO[B*L];
int32_t OB[B],LB[L],OM;uint16_t LS;
struct Acc{
int16_t v[2][H]{};int mirror[2]{};int8_t pc=0;
void apply_piece(int F,int T,int P,int D,int V){
pc-=V!=12;
for(int c=0;c<2;c++){
int mk=mirror[c]^c*56;
auto R=[&](int t,int s){return W+H*(384*((t^c)&1)+64*(t/2)+(s^mk));};
auto a=R(P,F),b=R(D,T),d=V<12?R(V,T):0;
#ifdef __AVX512BW__
for(int j=0;j<H;j+=32){
auto x=_mm512_sub_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((__m256i*)(b+j))),_mm512_cvtepi8_epi16(_mm256_loadu_si256((__m256i*)(a+j))));
if(d)x=_mm512_sub_epi16(x,_mm512_cvtepi8_epi16(_mm256_loadu_si256((__m256i*)(d+j))));
_mm512_storeu_si512(v[c]+j,_mm512_add_epi16(_mm512_loadu_si512(v[c]+j),x));}
#else
for(int j=0;j<H;j++)v[c][j]+=b[j]-a[j]-(d?d[j]:0);
#endif
}}};
inline void apply_piece(Acc&a,int col,int t,int sq,int s){
a.pc+=s;
for(int c=0;c<2;c++){
auto w=W+H*(384*(col!=c)+64*t+((c?sq^56:sq)^a.mirror[c]));
for(int j=0;j<H;j++)a.v[c][j]+=s*w[j];}}
inline void refresh_side(Acc&a,int c,const uint8_t bd[64]){
a.mirror[c]^=7;memset(a.v[c],0,H*2);
for(int i=0;i<64;i++)if(bd[i]<12){
int p=bd[i];auto w=W+H*(384*((p&1)!=c)+64*(p/2)+((c?i^56:i)^a.mirror[c]));
#ifdef __AVX512BW__
for(int j=0;j<H;j+=32)_mm512_storeu_si512(a.v[c]+j,_mm512_add_epi16(_mm512_loadu_si512(a.v[c]+j),_mm512_cvtepi8_epi16(_mm256_loadu_si256((__m256i*)(w+j)))));
#else
for(int j=0;j<H;j++)a.v[c][j]+=w[j];
#endif
}}
inline bool load_file(const char*p){
FILE*f=p?fopen(p,"rb"):0;if(!f)return 0;
static uint8_t D[NNUE_NET_RAW_BYTES];
if(fread(D,1,sizeof D,f)!=sizeof D)return fclose(f),0;
fclose(f);
size_t o=24;memcpy(&OM,D+12,4);
auto G=[&](void*dst,size_t n){memcpy(dst,D+o,n);o+=n;};
G(SQ,H*2);G(BF,H*2);G(WO,B*L*2);G(OB,B*4);G(&LS,2);G(LB,L*4);
for(int j=0;j<2*H;j++)for(int k=0;k<L;k++){
size_t i=j*L+k;int8_t v=((D[o+i/2]>>4*(i&1))&15)-8;
#if defined(__AVX512VNNI__)&&NNUE_L1==16
LW[(j/4*16+k)*4+j%4]=v;
#else
LW[k*NP+j]=v;
#endif
}
o+=H*L;size_t k=0;
for(int j=0;j<H;j++)for(int c=0;c<2;c++)for(int q=0;q<6;q++){
int r0=!q,r1=q?8:7,bs=(c*6+q)*64;
for(int r=r0;r<r1;r++)for(int fl=0;fl<8;fl++){
int i=(bs+r*8+fl)*H+j;
int pr=r==r0&&!fl?0:r==r0?W[i-H]:!fl?W[i-8*H]:(W[i-8*H]+W[i-H])>>1;
W[i]=((pr+((D[o+k/2]>>4*(k&1))&15)+8)&15)-8;k++;}}
const uint8_t*T=D+sizeof D-4*TC*H;
for(int c=0;c<TC;c++)for(int m=1;m<256;m++)for(int j=0;j<H;j++){
size_t i=(8*c+__builtin_ctz(m))*H+j;
TS[c][m][j]=TS[c][m&m-1][j]+((T[i/2]>>4*(i&1))&15)-8;}
return 1;}
inline int32_t evaluate(const Acc&a,int stm,uint64_t fl){
alignas(64) uint8_t a8[NP]{};
for(int p=0;p<2;p++){
int c=stm^p;auto t0=TS[c][fl&255],t1=TS[!c][fl>>8&255],t2=TS[c+2][fl>>16&255],t3=TS[!c+2][fl>>24&255];
#if NNUE_THREAT_ROWS==48
auto t4=TS[c+4][fl>>32&255],t5=TS[!c+4][fl>>40&255];
#endif
#if defined(__AVX512BW__)&&NNUE_S_SHIFT==10&&NNUE_HIDDEN%32==0
for(int j=0;j<H;j+=32){
auto ps=[j](int8_t*x,int8_t*y){return _mm512_cvtepi8_epi16(_mm256_add_epi8(_mm256_loadu_si256((__m256i*)(x+j)),_mm256_loadu_si256((__m256i*)(y+j))));};
auto ts=_mm512_add_epi16(ps(t0,t1),ps(t2,t3));
#if NNUE_THREAT_ROWS==48
ts=_mm512_add_epi16(ts,ps(t4,t5));
#endif
auto v=_mm512_add_epi16(_mm512_slli_epi16(_mm512_loadu_si512(a.v[c]+j),ES),ts);
v=_mm512_slli_epi16(v,15-SH);
auto x=_mm512_add_epi16(v,_mm512_mulhrs_epi16(v,_mm512_xor_si512(_mm512_load_si512(SQ+j),_mm512_set1_epi16(-32768))));
x=_mm512_max_epi16(_mm512_adds_epi16(x,_mm512_load_si512(BF+j)),_mm512_setzero_si512());
x=_mm512_slli_epi16(_mm512_min_epi16(x,_mm512_set1_epi16(256)),7);
_mm256_storeu_si256((__m256i*)(a8+p*H+j),_mm512_cvtusepi16_epi8(_mm512_srli_epi16(_mm512_mulhi_epu16(x,x),6)));}
#else
for(int j=0;j<H;j++){
int ts=t0[j]+t1[j]+t2[j]+t3[j];
#if NNUE_THREAT_ROWS==48
ts+=t4[j]+t5[j];
#endif
int x=std::clamp(BF[j]+((((a.v[c][j]<<ES)+ts)*SQ[j]+(1<<SH-1))>>SH),0,256);
a8[p*H+j]=std::min(255,x*x>>8);}
#endif
}
int bk=std::clamp((a.pc-2)/(32/B),0,B-1);int64_t sum=OB[bk];
#if defined(__AVX512VNNI__)&&NNUE_L1==16
__m512i sm[4]{};
for(int j=0;j<NP;j+=16)for(int i=0;i<4;i++){int32_t wd;memcpy(&wd,a8+j+i*4,4);sm[i]=_mm512_dpbusd_epi32(sm[i],_mm512_set1_epi32(wd),_mm512_loadu_si512(LW+(j+i*4)*16));}
int dt[16];_mm512_storeu_si512(dt,_mm512_add_epi32(_mm512_add_epi32(sm[0],sm[1]),_mm512_add_epi32(sm[2],sm[3])));
for(int k=0;k<L;k++){int32_t d=LB[k]+dt[k];
#else
for(int k=0;k<L;k++){int32_t d=LB[k];for(int j=0;j<2*H;j++)d+=a8[j]*LW[k*NP+j];
#endif
int64_t h1=std::clamp((int64_t(d)*LS+32768)>>16,int64_t(0),int64_t(256));
sum+=h1*h1*WO[bk*L+k];}
return(sum*OM)>>32;}}
