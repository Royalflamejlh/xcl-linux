// pc MODE SPV CACHEFILE : MODE = save (compile with an empty VkPipelineCache, write its data),
//   load (create the cache from CACHEFILE, compile), none (no VkPipelineCache at all). Prints ms.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
static void *slurp(const char*p,size_t*n){FILE*f=fopen(p,"rb");if(!f)return NULL;fseek(f,0,SEEK_END);*n=ftell(f);rewind(f);void*b=malloc(*n);fread(b,1,*n,f);fclose(f);return b;}
int main(int c,char**v){
  const char*mode=v[1];size_t sn;uint32_t*spv=slurp(v[2],&sn);if(!spv){puts("no spv");return 1;}
  VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO,0,"pc",1,"pc",1,VK_API_VERSION_1_2};
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,0,0,&ai};VkInstance in;if(vkCreateInstance(&ici,0,&in)){puts("no instance");return 1;}
  uint32_t n=16;VkPhysicalDevice pd[16];vkEnumeratePhysicalDevices(in,&n,pd);const char*want=getenv("PC_GPU");VkPhysicalDevice g=0;VkPhysicalDeviceProperties pr;
  for(uint32_t i=0;i<n;i++){vkGetPhysicalDeviceProperties(pd[i],&pr);if(pr.vendorID==0x10de&&(!want||strstr(pr.deviceName,want))){g=pd[i];break;}}
  if(!g){puts("no NVIDIA device");return 1;}vkGetPhysicalDeviceProperties(g,&pr);
  float pri=1;VkDeviceQueueCreateInfo q={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,0,1,&pri};
  uint32_t qn=8;VkQueueFamilyProperties qf[8];vkGetPhysicalDeviceQueueFamilyProperties(g,&qn,qf);for(uint32_t i=0;i<qn;i++)if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){q.queueFamilyIndex=i;break;}
  VkPhysicalDeviceVulkan12Features f12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};f12.samplerFilterMinmax=1;VkPhysicalDeviceFeatures2 f2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&f12};f2.features.samplerAnisotropy=1;
  VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f2,0,1,&q};VkDevice d;if(vkCreateDevice(g,&dci,0,&d)){puts("no device");return 1;}
  int ns=getenv("PC_SAMPLERS")?atoi(getenv("PC_SAMPLERS")):0; VkSampler smp[16]; VkSampler junk[16];
  if(getenv("PC_JUNK")) for(int i=0;i<atoi(getenv("PC_JUNK"));i++){VkSamplerCreateInfo ji={VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};ji.maxLod=100+i;vkCreateSampler(d,&ji,0,&junk[i]);}
  int smode=getenv("PC_SMODE")?atoi(getenv("PC_SMODE")):0; static VkSamplerReductionModeCreateInfo red[16];
  for(int k=0;k<ns;k++){int i=getenv("PC_REVERSE")?ns-1-k:k; VkSamplerCreateInfo si={VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};si.magFilter=si.minFilter=(i&1)?VK_FILTER_LINEAR:VK_FILTER_NEAREST;si.addressModeU=si.addressModeV=si.addressModeW=(VkSamplerAddressMode)(i%3);si.maxLod=i; if(i==7){ if(smode==1){si.compareEnable=1;si.compareOp=VK_COMPARE_OP_LESS;} if(smode==2){red[i].sType=VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;red[i].reductionMode=VK_SAMPLER_REDUCTION_MODE_MIN;si.pNext=&red[i];} if(smode==3){si.anisotropyEnable=1;si.maxAnisotropy=8;} if(smode==4){red[i].sType=VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;red[i].reductionMode=VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;si.pNext=&red[i];} if(smode==5){si.mipLodBias=-0.75f;si.minLod=0.5f;} } if(vkCreateSampler(d,&si,0,&smp[i]))puts("sampler failed");}
  VkDescriptorSetLayoutBinding sb={2,VK_DESCRIPTOR_TYPE_SAMPLER,ns,VK_SHADER_STAGE_COMPUTE_BIT,smp};
  VkDescriptorSetLayoutBinding b[2]={{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0},{1,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0}};
  VkDescriptorSetLayoutBinding all[4]; all[0]=b[0]; all[1]=b[1]; int nb=getenv("PC_EXTRA")?2:1; if(ns){all[nb]=sb; nb++; VkDescriptorSetLayoutBinding tb={3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1,VK_SHADER_STAGE_COMPUTE_BIT,0}; all[nb]=tb; nb++;}
  VkDescriptorSetLayoutCreateInfo sl={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,0,0,nb,all};VkDescriptorSetLayout dsl;vkCreateDescriptorSetLayout(d,&sl,0,&dsl);
  VkPipelineLayoutCreateInfo pl={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,0,0,1,&dsl};VkPipelineLayout lay;vkCreatePipelineLayout(d,&pl,0,&lay);
  VkShaderModuleCreateInfo sm={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,0,0,sn,spv};VkShaderModule m;vkCreateShaderModule(d,&sm,0,&m);
  VkPipelineCache pc=VK_NULL_HANDLE;size_t cn=0;void*cd=NULL;
  if(strcmp(mode,"none")){ if(!strcmp(mode,"load"))cd=slurp(v[3],&cn);
    VkPipelineCacheCreateInfo pci={VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,0,0,cn,cd};vkCreatePipelineCache(d,&pci,0,&pc);}
  VkComputePipelineCreateInfo ci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=m;ci.stage.pName="main";ci.layout=lay;
  if(getenv("PC_WAIT")){struct timespec w={atoi(getenv("PC_WAIT")),0};nanosleep(&w,0);}
  VkPipeline p;double t=now();VkResult r=vkCreateComputePipelines(d,pc,1,&ci,0,&p);double ms=now()-t;
  double t2=now();VkPipeline p2;vkCreateComputePipelines(d,pc,1,&ci,0,&p2);double ms2=now()-t2;
  size_t on=0;if(pc)vkGetPipelineCacheData(d,pc,&on,0);
  if(!strcmp(mode,"save")){void*o=malloc(on);vkGetPipelineCacheData(d,pc,&on,o);FILE*f=fopen(v[3],"wb");fwrite(o,1,on,f);fclose(f);}
  printf("%-5s %s  create %8.1f ms  (again in this process %6.1f ms)  result %d  cache in %zu B, out %zu B\n",mode,pr.deviceName,ms,ms2,r,cn,on);
  return 0;}
