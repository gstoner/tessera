#pragma once
#include <algorithm>
#include <atomic>
#include <iterator>
// Included in matmul_prepared.cpp after shared ownership/ordering helpers.
// Interprets compiler-projected dataflow and launch arguments, never op names.
namespace {
std::atomic<uint64_t> nativeFrameNextThread{1};
uint64_t nativeFrameThreadIdentity() {
  thread_local const uint64_t identity=nativeFrameNextThread.fetch_add(1,std::memory_order_relaxed);
  return identity;
}
struct NativeFrameStage {
  CUfunction function = nullptr;
  // operandCount pointers precede the scalars: inputCount reads plus one
  // written buffer for schemas 1-3, the ordered access list for schema 4.
  uint32_t inputCount = 0, scalarCount = 0, operandCount = 0;
  std::array<uint32_t,12> buffers{};
  std::array<int64_t,8> scalars{};
  std::array<uint32_t,3> grid{}, block{};
};
struct NativeFrameOwner {
  CUcontext context = nullptr;
  const uint64_t thread=nativeFrameThreadIdentity();
  unsigned long long identity = 0;
  CUstream stream = nullptr;
  std::shared_ptr<Scratch> arena;
  std::vector<TesseraNvidiaMatmulHostView> descriptors;
  std::vector<uint32_t> roots, outputs;
  std::vector<size_t> offsets;
  std::vector<CUmodule> modules;
  std::vector<NativeFrameStage> stages, capacityStages;
  std::vector<TesseraNvidiaMatmulHostView> activeDescriptors;
  std::vector<TesseraNvidiaNativeFrameRowPlanV2> rowPlans;
  std::vector<uint8_t> rowBuffers;
  uint32_t rowRoot = 0;
  int64_t rowBound = 0;
  TesseraNvidiaNativeShapeFunctionV3 shapeFunction = nullptr;
  size_t shapeRootWords = 0, shapePlanWords = 0;
  std::vector<CUdeviceptr> bindings;
  std::vector<unsigned long long> allocationIds;
  std::vector<uint64_t> producerStreams;
  size_t bytes = 0;
  uint64_t generation = 0;
  bool resident = false, poisoned = false;
  // AR-DECODE-PROGRAM-1 S2a: schema-4 owners carry status words and in-place
  // roots; only invoke_v4 may run them.
  bool effectful = false;
  std::vector<uint32_t> statusIds;
  ~NativeFrameOwner() {
    if (getpid()!=process || !context || cuCtxPushCurrent(context)!=CUDA_SUCCESS) return;
    unsigned long long live=0;
    if (cuCtxGetId(context,&live)==CUDA_SUCCESS && live==identity) {
      if (stream) cuStreamSynchronize(stream);
      if (stream) cuStreamDestroy(stream);
      for (CUmodule module : modules) if (module) cuModuleUnload(module);
    }
    CUcontext previous=nullptr;cuCtxPopCurrent(&previous);
  }
};
std::map<uint64_t,std::unique_ptr<NativeFrameOwner>> nativeFrames;
bool nativeFrameContext(NativeFrameOwner &owner) {
  if (nativeFrameThreadIdentity()!=owner.thread)
    return bad("native frame thread changed"),false;
  if (owner.poisoned) return bad("native frame requires context teardown after failed completion"),false;
  CUcontext active=nullptr;unsigned long long live=0;
  if (!ok(cuCtxGetCurrent(&active),"get native frame context")) return false;
  if (!active && !ok(cuCtxSetCurrent(owner.context),"restore native frame context")) return false;
  if ((active && active!=owner.context) ||
      !ok(cuCtxGetId(owner.context,&live),"native frame context identity") || live!=owner.identity)
    return bad("native frame context changed"),false;
  return true;
}
bool nativeFrameDrain(NativeFrameOwner &owner, bool status) {
  const std::string saved=error;
  bool completed=ok(cuStreamSynchronize(owner.stream),"complete native frame");
  if (!completed) owner.poisoned=true;
  if (!status) error=saved;
  return status && completed;
}
bool nativeFrameView(const TesseraNvidiaMatmulHostView &actual,
                     const TesseraNvidiaMatmulHostView &expected) {
  size_t width=(expected.dtype==1 || expected.dtype==4)?4:2;
  return actual.data && reinterpret_cast<uintptr_t>(actual.data)%width==0 &&
      actual.bytes==expected.bytes && actual.dtype==expected.dtype &&
      actual.rank==2 && actual.shape[0]==expected.shape[0] &&
      actual.shape[1]==expected.shape[1] &&
      (actual.shape[0]==1 || actual.strides[0]==expected.strides[0]) &&
      (actual.shape[1]==1 || actual.strides[1]==expected.strides[1]) &&
      reinterpret_cast<uintptr_t>(actual.data)<=UINTPTR_MAX-actual.bytes;
}
bool nativeFrameOverlap(uintptr_t a,size_t ab,uintptr_t b,size_t bb) {
  return a<b+bb && b<a+ab;
}
bool nativeFrameViews(NativeFrameOwner &owner,
    const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    const TesseraNvidiaMatmulHostView *outputs,size_t outputCount,bool resident,
    const std::vector<TesseraNvidiaMatmulHostView> &expected) {
  if (!roots || !outputs || rootCount!=owner.roots.size() || outputCount!=owner.outputs.size())
    return bad("native frame root/output count differs"),false;
  for (size_t i=0;i<rootCount;++i)
    if (!nativeFrameView(roots[i],expected[owner.roots[i]]))
      return bad("native frame root shape/stride/storage differs"),false;
  for (size_t i=0;i<outputCount;++i) {
    if (!nativeFrameView(outputs[i],expected[owner.outputs[i]]))
      return bad("native frame output shape/stride/storage differs"),false;
    uintptr_t a=reinterpret_cast<uintptr_t>(outputs[i].data);
    if (!resident) for (size_t j=0;j<rootCount;++j)
      if (nativeFrameOverlap(a,outputs[i].bytes,
          reinterpret_cast<uintptr_t>(roots[j].data),roots[j].bytes))
        return bad("native frame host output aliases a root"),false;
    for (size_t j=0;j<i;++j)
      if (nativeFrameOverlap(a,outputs[i].bytes,
          reinterpret_cast<uintptr_t>(outputs[j].data),outputs[j].bytes))
        return bad("native frame outputs overlap"),false;
  }
  return true;
}
// Execute compiled shape IR into local storage. Only this native layer
// interprets the resulting typed descriptors and launch ABI. The selected
// capacity plan was checked before creating the owner; actual plans cannot
// enlarge storage or launch bounds, alter topology or mutate retained state.
bool planNativeFrameShape(const NativeFrameOwner &owner,
    const int64_t *rootDimensions,size_t rootWords,
    std::vector<TesseraNvidiaMatmulHostView> &descriptors,
    std::vector<NativeFrameStage> &stages) {
  if (!owner.shapeFunction || !rootDimensions || rootWords!=owner.shapeRootWords ||
      rootWords!=2*owner.roots.size() ||
      owner.shapePlanWords!=2*owner.descriptors.size()+11*owner.capacityStages.size())
    return bad("native shape frame dimension/plan extent differs"),false;
  std::vector<int64_t> plan(owner.shapePlanWords,0);
  if (owner.shapeFunction(rootDimensions,plan.data())!=0)
    return bad("native shape program rejected root dimensions"),false;
  descriptors=owner.descriptors;stages=owner.capacityStages;
  for (size_t i=0;i<descriptors.size();++i) {
    auto &view=descriptors[i];const auto &capacity=owner.descriptors[i];
    int64_t rows=plan[i*2],columns=plan[i*2+1];
    if (rows<=0 || columns<=0 || rows>capacity.shape[0] || columns>capacity.shape[1])
      return bad("native shape plan exceeds selected buffer capacity"),false;
    const size_t width=view.dtype==1?4:2;
    const __int128 bytes=static_cast<__int128>(rows)*columns*width;
    if (bytes>INT64_MAX || bytes>capacity.bytes)
      return bad("native shape plan byte extent exceeds selected capacity"),false;
    view.shape[0]=rows;view.shape[1]=columns;view.bytes=size_t(bytes);
    view.strides[0]=columns*int64_t(width);view.strides[1]=int64_t(width);
  }
  for (size_t i=0;i<owner.roots.size();++i)
    for (size_t axis=0;axis<2;++axis)
      if (descriptors[owner.roots[i]].shape[axis]!=rootDimensions[i*2+axis])
        return bad("native shape plan changed an original root dimension"),false;
  size_t cursor=2*descriptors.size();
  for (auto &stage : stages) {
    for (size_t j=0;j<8;++j) {
      int64_t actual=plan[cursor++];
      if (j>=stage.scalarCount ? actual!=0 : actual<=0 || actual>stage.scalars[j])
        return bad("native shape plan scalar differs from selected ABI capacity"),false;
      if (j<stage.scalarCount) stage.scalars[j]=actual;
    }
    for (size_t axis=0;axis<3;++axis) {
      int64_t actual=plan[cursor++];
      if (actual<=0 || uint64_t(actual)>stage.grid[axis])
        return bad("native shape plan grid exceeds selected launch capacity"),false;
      stage.grid[axis]=uint32_t(actual);
    }
  }
  return true;
}

// Pure active-frame planning. No retained fields, CUDA events, snapshots or
// output bytes change until every actual view and borrowed allocation passes.
bool planNativeFrameActive(const NativeFrameOwner &owner,
    const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    std::vector<TesseraNvidiaMatmulHostView> &descriptors,
    std::vector<NativeFrameStage> &stages) {
  if (owner.shapeFunction) {
    if (!roots || rootCount!=owner.roots.size())
      return bad("native shape frame root count differs"),false;
    std::vector<int64_t> dimensions;
    dimensions.reserve(2*rootCount);
    for (size_t i=0;i<rootCount;++i) {
      if (roots[i].rank!=2) return bad("native shape root rank differs"),false;
      dimensions.push_back(roots[i].shape[0]);dimensions.push_back(roots[i].shape[1]);
    }
    return planNativeFrameShape(owner,dimensions.data(),dimensions.size(),descriptors,stages);
  }
  descriptors=owner.descriptors;stages=owner.capacityStages;
  if (!owner.rowBound) return true;
  if (!roots || rootCount!=owner.roots.size())
    return bad("bounded native frame root count differs"),false;
  auto binding=std::find(owner.roots.begin(),owner.roots.end(),owner.rowRoot);
  if (binding==owner.roots.end()) return bad("bounded native row root is not an input"),false;
  int64_t rows=roots[std::distance(owner.roots.begin(),binding)].shape[0];
  if (rows<=0 || rows>owner.rowBound)
    return bad("bounded native frame active rows exceed capacity"),false;
  for (size_t i=0;i<descriptors.size();++i) if (owner.rowBuffers[i]) {
    auto &view=descriptors[i];view.shape[0]=rows;
    view.bytes=size_t(rows)*size_t(view.shape[1])*(view.dtype==1?4:2);
  }
  for (size_t i=0;i<stages.size();++i) {
    auto &stage=stages[i];const auto &plan=owner.rowPlans[i];
    for (size_t j=0;j<stage.scalarCount;++j)
      if (plan.scalar_multipliers[j]) stage.scalars[j]=rows*plan.scalar_multipliers[j];
    for (size_t axis=0;axis<3;++axis) if (plan.grid_multipliers[axis]) {
      // Metadata planning already proved every capacity product fits i64.
      __int128 value=static_cast<__int128>(rows)*plan.grid_multipliers[axis];
      stage.grid[axis]=uint32_t((value+plan.grid_divisors[axis]-1)/plan.grid_divisors[axis]);
    }
  }
  return true;
}
bool submitNativeFrameStage(NativeFrameOwner &owner,size_t index) {
  auto &stage=owner.stages[index];
  std::array<CUdeviceptr,12> pointers{};
  std::array<void *,20> arguments{};
  size_t cursor=0;
  for (size_t i=0;i<stage.operandCount;++i) {
    pointers[i]=owner.bindings[stage.buffers[i]];
    arguments[cursor++]=&pointers[i];
  }
  for (size_t i=0;i<stage.scalarCount;++i) arguments[cursor++]=&stage.scalars[i];
  return ok(cuLaunchKernel(stage.function,stage.grid[0],stage.grid[1],stage.grid[2],
      stage.block[0],stage.block[1],stage.block[2],0,owner.stream,arguments.data(),nullptr),
      "launch native program member");
}
bool submitNativeFrame(NativeFrameOwner &owner) {
  for (size_t i=0;i<owner.stages.size();++i)
    if (!submitNativeFrameStage(owner,i)) return false;
  return true;
}
int invokeNativeFrame(uint64_t handle,const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    const uint64_t *streams,size_t producerCount,
    const TesseraNvidiaMatmulHostView *outputs,size_t outputCount) {
  auto found=nativeFrames.find(handle);
  if (found==nativeFrames.end()) return bad("invalid native frame handle");
  auto &owner=*found->second;
  if (owner.effectful) return bad("effectful native frame requires invoke_v4");
  bool resident=streams!=nullptr;
  if ((resident && producerCount!=rootCount) || (!resident && producerCount))
    return bad("native frame producer stream count differs");
  std::vector<TesseraNvidiaMatmulHostView> activeDescriptors;
  std::vector<NativeFrameStage> activeStages;
  if (!planNativeFrameActive(owner,roots,rootCount,activeDescriptors,activeStages) ||
      !nativeFrameViews(owner,roots,rootCount,outputs,outputCount,resident,activeDescriptors) ||
      !nativeFrameContext(owner)) return 1;
  std::vector<CUdeviceptr> bindings(owner.descriptors.size());
  std::vector<unsigned long long> allocationIds(rootCount);
  std::vector<uint64_t> nextStreams;
  if (resident) nextStreams.assign(streams,streams+producerCount);
  for (size_t i=0;i<bindings.size();++i) bindings[i]=owner.arena->base+owner.offsets[i];
  if (resident) {
    for (size_t i=0;i<rootCount;++i) {
      auto pointer=static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(roots[i].data));
      if (!residentAllocation(pointer,roots[i].bytes,owner.context) ||
          nativeFrameOverlap(uintptr_t(pointer),roots[i].bytes,
              uintptr_t(owner.arena->base),owner.arena->capacity) ||
          !ok(cuPointerGetAttribute(&allocationIds[i],CU_POINTER_ATTRIBUTE_BUFFER_ID,pointer),
              "native frame root allocation identity"))
        return bad("native frame resident root capacity/context/private span differs");
      bindings[owner.roots[i]]=pointer;
    }
  }
  // Validate every producer before committing the previously valid frame.
  ProducerEvents ordering;
  if (resident && !ordering.wait(owner.context,owner.stream,streams,producerCount)) {
    nativeFrameDrain(owner,false);return 1;
  }
  owner.generation=0;
  ++owner.arena->generation;
  owner.activeDescriptors=std::move(activeDescriptors);
  owner.stages=std::move(activeStages);
  owner.bindings=std::move(bindings);
  auto *host=static_cast<unsigned char *>(owner.arena->host);
  bool status=true;
  if (!resident) {
    // Snapshot all host roots before any upload or caller output is committed.
    for (size_t i=0;i<rootCount;++i)
      std::memcpy(host+owner.offsets[owner.roots[i]],roots[i].data,roots[i].bytes);
    for (size_t i=0;i<rootCount && status;++i) {
      size_t id=owner.roots[i];
      status=ok(cuMemcpyHtoDAsync(owner.bindings[id],host+owner.offsets[id],roots[i].bytes,
          owner.stream),"upload native program root");
    }
  }
  if (status) status=submitNativeFrame(owner);
  for (size_t i=0;i<outputCount && status;++i) {
    size_t id=owner.outputs[i];
    status=ok(cuMemcpyDtoHAsync(host+owner.offsets[id],owner.bindings[id],outputs[i].bytes,
        owner.stream),"stage native program output");
  }
  if (!nativeFrameDrain(owner,status)) return 1;
  for (size_t i=0;i<outputCount;++i)
    std::memcpy(outputs[i].data,host+owner.offsets[owner.outputs[i]],outputs[i].bytes);
  owner.resident=resident;
  owner.producerStreams=std::move(nextStreams);
  owner.allocationIds=std::move(allocationIds);
  owner.generation=owner.arena->generation;
  return 0;
}
} // namespace

namespace {
// Pure metadata planning shared by production preparation and the optional
// test observer. No CUDA calls, modules, streams or arena allocation occur here.
int validateNativeFrameMetadata(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV1 *steps,size_t stageCount,
    NativeFrameOwner &owner) {
  if (!buffers || !roles || !steps || count<2 || count>128 ||
      stageCount<1 || stageCount>64) return bad("invalid native frame metadata extent");
    std::vector<bool> initialized(count,false),read(count,false);
    for (size_t i=0;i<count;++i) {
      const auto &buffer=buffers[i];
      size_t width=buffer.dtype==1?4:2;
      if (buffer.data || buffer.rank!=2 || buffer.dtype<1 || buffer.dtype>3 ||
          roles[i]>2 || buffer.shape[0]<=0 || buffer.shape[1]<=0 ||
          buffer.shape[0]>INT32_MAX || buffer.shape[1]>INT32_MAX)
        return bad("native frame physical buffer capacity/layout differs");
      const __int128 bytes=(__int128)buffer.shape[0]*buffer.shape[1]*width;
      if (bytes>INT64_MAX || bytes!=buffer.bytes ||
          buffer.strides[0]!=int64_t(buffer.shape[1]*width) ||
          buffer.strides[1]!=int64_t(width) ||
          owner.bytes>SIZE_MAX-255 || buffer.bytes>SIZE_MAX-owner.bytes-255)
        return bad("native frame physical buffer capacity/layout differs");
      owner.descriptors.push_back(buffer);
      owner.offsets.push_back(owner.bytes);
      owner.bytes=(owner.bytes+buffer.bytes+255)&~size_t(255);
      if (roles[i]==0) {owner.roots.push_back(i);initialized[i]=true;}
      if (roles[i]==2) owner.outputs.push_back(i);
    }
    if (owner.roots.empty() || owner.outputs.empty()) return bad("native frame needs roots and outputs");
    for (size_t i=0;i<stageCount;++i) {
      const auto &source=steps[i];
      if (!source.image || !source.image_bytes || source.image_bytes>16*1024*1024 ||
          !source.entry || !source.entry[0] || source.input_count<1 ||
          source.input_count>8 || source.scalar_count>8)
        return bad("native frame member metadata differs");
      NativeFrameStage stage;
      stage.inputCount=source.input_count;stage.scalarCount=source.scalar_count;
      stage.operandCount=source.input_count+1;
      for (size_t j=0;j<=stage.inputCount;++j) {
        size_t id=source.buffers[j];
        if (id>=count || (j<stage.inputCount ? !initialized[id] : initialized[id]))
          return bad("native frame reads uninitialized storage or overwrites live storage");
        stage.buffers[j]=id;
        if (j<stage.inputCount) read[id]=true;
      }
      initialized[source.buffers[source.input_count]]=true;
      uint64_t threads=1;
      for (size_t axis=0;axis<3;++axis) {
        if (!source.grid[axis] || source.grid[axis]>(axis?65535u:2147483647u) ||
            !source.block[axis] || source.block[axis]>(axis==2?64u:1024u))
          return bad("native frame launch geometry exceeds device bounds");
        stage.grid[axis]=source.grid[axis];stage.block[axis]=source.block[axis];
        threads*=source.block[axis];
      }
      if (threads>1024) return bad("native frame block exceeds thread capacity");
      for (size_t j=0;j<stage.scalarCount;++j) {
        // The wire field and LLVM kernel parameter are int64_t/i64.
        // Buffer axes and launch geometry are checked independently above.
        if (source.scalars[j]<=0)
          return bad("native frame scalar must be a positive i64 value");
        stage.scalars[j]=source.scalars[j];
      }
      owner.stages.push_back(stage);
    }
    for (size_t i=0;i<count;++i)
      if (!initialized[i] || (roles[i]==1 && !read[i]))
        return bad("native frame has unwritten or unconsumed private storage");
  return 0;
}
} // namespace

namespace {
int validateNativeFrameRows(NativeFrameOwner &owner,const uint8_t *rowBuffers,
    uint32_t rowRoot,int64_t rowBound,const TesseraNvidiaNativeFrameRowPlanV2 *plans) {
  if (!rowBuffers || !plans || rowBound<=0 || rowBound>INT32_MAX ||
      rowRoot>=owner.descriptors.size() || rowBuffers[rowRoot]!=1 ||
      std::find(owner.roots.begin(),owner.roots.end(),rowRoot)==owner.roots.end())
    return bad("bounded native frame row binding metadata differs");
  for (size_t i=0;i<owner.descriptors.size();++i)
    if (rowBuffers[i]>1 || (rowBuffers[i] && owner.descriptors[i].shape[0]!=rowBound))
      return bad("bounded native frame buffer capacity differs from row binding");
  for (size_t i=0;i<owner.stages.size();++i) {
    const auto &stage=owner.stages[i];const auto &plan=plans[i];
    for (size_t j=0;j<8;++j) {
      int64_t multiple=plan.scalar_multipliers[j];
      __int128 value=static_cast<__int128>(rowBound)*multiple;
      if (multiple<0 || value>INT64_MAX ||
          (j>=stage.scalarCount ? multiple!=0 : multiple && value!=stage.scalars[j]))
        return bad("bounded native frame scalar expression differs from capacity");
    }
    for (size_t axis=0;axis<3;++axis) {
      int64_t multiple=plan.grid_multipliers[axis], divisor=plan.grid_divisors[axis];
      __int128 value=static_cast<__int128>(rowBound)*multiple;
      if (multiple<0 || divisor<=0 || value>INT64_MAX || (!multiple && divisor!=1) ||
          (multiple && (value+divisor-1)/divisor!=stage.grid[axis]))
        return bad("bounded native frame grid expression differs from capacity");
    }
  }
  owner.rowRoot=rowRoot;owner.rowBound=rowBound;
  owner.rowBuffers.assign(rowBuffers,rowBuffers+owner.descriptors.size());
  owner.rowPlans.assign(plans,plans+owner.stages.size());
  return 0;
}
// Shared by schemas 1-4: bind the exact live context, load each member image
// once, check every kernel's pointer/scalar parameter ABI, then own a stream
// and a dedicated arena. Any failure leaves no registered handle.
template <class Step>
int loadNativeFrame(std::unique_ptr<NativeFrameOwner> &owner,const Step *steps,
    size_t stageCount,size_t count,uint64_t *handle) {
  if (!current(owner->context) ||
      !ok(cuCtxGetId(owner->context,&owner->identity),"native frame context identity"))
    return bad("native frame requires an exact live SM120 context");
  owner->modules.reserve(stageCount);
  std::map<std::string,size_t> images;
  for (size_t i=0;i<stageCount;++i) {
    std::string image(static_cast<const char *>(steps[i].image),steps[i].image_bytes);
    if (image.find('\0')!=std::string::npos || image.find(".target sm_120a")==std::string::npos)
      return bad("native frame requires a complete SM120a PTX image");
    auto imageFound=images.find(image);
    size_t id=0;
    if (imageFound==images.end()) {
      id=owner->modules.size();owner->modules.push_back(nullptr);
      if (!ok(cuModuleLoadData(&owner->modules[id],image.c_str()),"load native program image")) return 1;
      images.emplace(std::move(image),id);
    } else id=imageFound->second;
    if (!ok(cuModuleGetFunction(&owner->stages[i].function,owner->modules[id],steps[i].entry),
        "resolve native program entry")) return 1;
    auto &stage=owner->stages[i];
    size_t params=stage.operandCount+stage.scalarCount;
    for (size_t j=0;j<params;++j) {
      size_t offset=0,bytes=0;
      if (!ok(cuFuncGetParamInfo(stage.function,j,&offset,&bytes),"native member parameter ABI") ||
          offset!=j*8 || bytes!=8) return bad("native member pointer/scalar parameter ABI differs");
    }
    size_t offset=0,bytes=0;
    if (cuFuncGetParamInfo(stage.function,params,&offset,&bytes)!=CUDA_ERROR_INVALID_VALUE)
      return bad("native member parameter count differs");
  }
  if (!ok(cuStreamCreate(&owner->stream,CU_STREAM_NON_BLOCKING),"create native program stream")) return 1;
  // Reuse the allocator implementation with dedicated program storage.
  // Other prepared owners cannot invalidate this frame's profile or outputs.
  owner->arena=std::make_shared<Scratch>();
  owner->arena->context=owner->context;owner->arena->identity=owner->identity;
  if (!owner->arena->grow(owner->bytes) || !owner->arena->growHost(owner->bytes)) return 1;
  owner->bindings.resize(count);
  owner->capacityStages=owner->stages;
  owner->activeDescriptors=owner->descriptors;
  const uint64_t id=nextHandle++;
  nativeFrames.emplace(id,std::move(owner));*handle=id;return 0;
}
int prepareNativeFrame(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV1 *steps,size_t stageCount,
    const uint8_t *rowBuffers,uint32_t rowRoot,int64_t rowBound,
    const TesseraNvidiaNativeFrameRowPlanV2 *plans,uint64_t *handle,
    TesseraNvidiaNativeShapeFunctionV3 shapeFunction=nullptr,
    size_t rootWords=0,size_t planWords=0) {
  error.clear();if (handle) *handle=0;
  if (getpid()!=process) return bad("native frame cannot cross fork");
  if (!handle) return bad("invalid native frame metadata extent");
  std::lock_guard<std::mutex> lock(mutex);
  try {
    auto owner=std::make_unique<NativeFrameOwner>();
    if (int status=validateNativeFrameMetadata(
            buffers,roles,count,steps,stageCount,*owner)) return status;
    if (rowBound || rowBuffers || plans)
      if (int status=validateNativeFrameRows(*owner,rowBuffers,rowRoot,rowBound,plans)) return status;
    if (shapeFunction || rootWords || planWords) {
      if (!shapeFunction || rowBound || rowBuffers || plans ||
          rootWords!=2*owner->roots.size() || planWords!=2*count+11*stageCount)
        return bad("native shape frame requires its exact compiled plan ABI");
      owner->shapeFunction=shapeFunction;owner->shapeRootWords=rootWords;owner->shapePlanWords=planWords;
      owner->capacityStages=owner->stages;
      std::vector<int64_t> dimensions;
      for (auto id : owner->roots) {
        dimensions.push_back(owner->descriptors[id].shape[0]);
        dimensions.push_back(owner->descriptors[id].shape[1]);
      }
      std::vector<TesseraNvidiaMatmulHostView> checked;
      std::vector<NativeFrameStage> stages;
      if (!planNativeFrameShape(*owner,dimensions.data(),dimensions.size(),checked,stages)) return 1;
      for (size_t i=0;i<count;++i)
        if (checked[i].shape[0]!=buffers[i].shape[0] || checked[i].shape[1]!=buffers[i].shape[1])
          return bad("native shape capacity projection differs from selected buffers");
      for (size_t i=0;i<stageCount;++i) {
        for (size_t j=0;j<stages[i].scalarCount;++j)
          if (stages[i].scalars[j]!=steps[i].scalars[j])
            return bad("native shape capacity projection differs from selected scalars");
        for (size_t axis=0;axis<3;++axis)
          if (stages[i].grid[axis]!=steps[i].grid[axis])
            return bad("native shape capacity projection differs from selected grid");
      }
    }
    return loadNativeFrame(owner,steps,stageCount,count,handle);
  } catch (...) {return bad("native frame preparation failed");}
}
// AR-DECODE-PROGRAM-1 S2a: schema-4 metadata. The compiler derived in-place
// legality; this checks the same dataflow independently so a forged record
// cannot read unwritten storage, write a root it does not own, or reuse a
// status word. Pure: no CUDA calls.
int validateEffectfulMetadata(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV4 *steps,size_t stageCount,
    const uint32_t *outputIds,size_t outputCount,NativeFrameOwner &owner) {
  if (!buffers || !roles || !steps || !outputIds || count<2 || count>128 ||
      stageCount<1 || stageCount>64 || outputCount<1 || outputCount>count)
    return bad("invalid effectful native frame metadata extent");
  std::vector<bool> initialized(count,false),read(count,false),updated(count,false),used(count,false);
  for (size_t i=0;i<count;++i) {
    const auto &buffer=buffers[i];
    if (buffer.data || buffer.rank!=2 || (buffer.dtype!=1 && buffer.dtype!=4) || roles[i]>4 ||
        buffer.shape[0]<=0 || buffer.shape[1]<=0 ||
        buffer.shape[0]>INT32_MAX || buffer.shape[1]>INT32_MAX)
      return bad("effectful native frame buffer storage/layout differs");
    const __int128 bytes=(__int128)buffer.shape[0]*buffer.shape[1]*4;
    if (bytes>INT64_MAX || bytes!=buffer.bytes || buffer.strides[0]!=buffer.shape[1]*4 ||
        buffer.strides[1]!=4 || owner.bytes>SIZE_MAX-255 || buffer.bytes>SIZE_MAX-owner.bytes-255)
      return bad("effectful native frame buffer storage/layout differs");
    if (roles[i]==4 && (buffer.dtype!=4 || buffer.bytes!=4))
      return bad("effectful native frame status word must be one i32");
    owner.descriptors.push_back(buffer);
    owner.offsets.push_back(owner.bytes);
    owner.bytes=(owner.bytes+buffer.bytes+255)&~size_t(255);
    if (roles[i]==0 || roles[i]==3) {owner.roots.push_back(i);initialized[i]=true;}
    if (roles[i]==4) owner.statusIds.push_back(i);
  }
  std::vector<bool> returned(count,false);
  for (size_t i=0;i<outputCount;++i) {
    uint32_t id=outputIds[i];
    if (id>=count || returned[id] || (roles[id]!=2 && roles[id]!=3))
      return bad("effectful native frame outputs must be distinct output or inout buffers");
    returned[id]=true;owner.outputs.push_back(id);
  }
  for (size_t i=0;i<count;++i)
    if ((roles[i]==2 || roles[i]==3) && !returned[i])
      return bad("effectful native frame output or inout buffer is not returned");
  if (owner.roots.empty()) return bad("effectful native frame needs roots");
  for (size_t i=0;i<stageCount;++i) {
    const auto &source=steps[i];
    if (!source.image || !source.image_bytes || source.image_bytes>16*1024*1024 ||
        !source.entry || !source.entry[0] || source.operand_count<2 ||
        source.operand_count>12 || source.scalar_count>8)
      return bad("effectful native frame member metadata differs");
    NativeFrameStage stage;
    stage.operandCount=source.operand_count;stage.scalarCount=source.scalar_count;
    std::vector<size_t> writes;
    for (size_t j=0;j<stage.operandCount;++j) {
      size_t id=source.buffers[j];
      uint8_t access=source.access[j];
      if (id>=count || access>3) return bad("effectful native frame operand differs");
      bool legal=false;
      switch (access) {
      case 0: legal=initialized[id] && roles[id]!=4; read[id]=true; break;
      case 1: legal=(roles[id]==1 || roles[id]==2) && !initialized[id]; writes.push_back(id); break;
      case 2: legal=roles[id]==3; updated[id]=true; break;
      case 3: legal=roles[id]==4 && !used[id] && j+1==stage.operandCount; break;
      }
      if (!legal) return bad("effectful native frame reads unwritten storage, writes storage it does not own, or reuses a status word");
      used[id]=true;
      stage.buffers[j]=id;
    }
    if (source.access[stage.operandCount-1]!=3)
      return bad("each effectful native frame member owns one trailing status word");
    for (size_t id : writes) initialized[id]=true;
    uint64_t threads=1;
    for (size_t axis=0;axis<3;++axis) {
      if (!source.grid[axis] || source.grid[axis]>(axis?65535u:2147483647u) ||
          !source.block[axis] || source.block[axis]>(axis==2?64u:1024u))
        return bad("native frame launch geometry exceeds device bounds");
      stage.grid[axis]=source.grid[axis];stage.block[axis]=source.block[axis];
      threads*=source.block[axis];
    }
    if (threads>1024) return bad("native frame block exceeds thread capacity");
    for (size_t j=0;j<stage.scalarCount;++j) {
      if (source.scalars[j]<0) return bad("effectful native frame scalar must be a non-negative i64 value");
      stage.scalars[j]=source.scalars[j];
    }
    owner.stages.push_back(stage);
  }
  for (size_t i=0;i<count;++i)
    if (!used[i] || (roles[i]==1 && !read[i]) || ((roles[i]==1 || roles[i]==2) && !initialized[i]) ||
        (roles[i]==3 && !updated[i]))
      return bad("effectful native frame has unused, unwritten or mislabeled storage");
  owner.effectful=true;
  return 0;
}
int invokeEffectfulFrame(uint64_t handle,const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    const TesseraNvidiaMatmulHostView *outputs,size_t outputCount,int32_t *status,size_t statusCount) {
  auto found=nativeFrames.find(handle);
  if (found==nativeFrames.end()) return bad("invalid native frame handle");
  auto &owner=*found->second;
  if (!owner.effectful) return bad("invoke_v4 requires an effectful native frame");
  if ((status && statusCount!=owner.statusIds.size()) || (!status && statusCount))
    return bad("effectful native frame status extent differs");
  if (!nativeFrameViews(owner,roots,rootCount,outputs,outputCount,false,owner.descriptors) ||
      !nativeFrameContext(owner)) return 1;
  owner.generation=0;
  ++owner.arena->generation;
  owner.stages=owner.capacityStages;
  for (size_t i=0;i<owner.bindings.size();++i) owner.bindings[i]=owner.arena->base+owner.offsets[i];
  auto *host=static_cast<unsigned char *>(owner.arena->host);
  // Snapshot every root before any upload, so a caller output never feeds back.
  for (size_t i=0;i<rootCount;++i)
    std::memcpy(host+owner.offsets[owner.roots[i]],roots[i].data,roots[i].bytes);
  bool ok_=true;
  for (size_t i=0;i<rootCount && ok_;++i) {
    size_t id=owner.roots[i];
    ok_=ok(cuMemcpyHtoDAsync(owner.bindings[id],host+owner.offsets[id],roots[i].bytes,owner.stream),
          "upload effectful native program root");
  }
  for (size_t i=0;i<owner.statusIds.size() && ok_;++i)
    ok_=ok(cuMemsetD32Async(owner.bindings[owner.statusIds[i]],0,1,owner.stream),"zero native member status");
  if (ok_) ok_=submitNativeFrame(owner);
  for (size_t i=0;i<owner.statusIds.size() && ok_;++i) {
    size_t id=owner.statusIds[i];
    ok_=ok(cuMemcpyDtoHAsync(host+owner.offsets[id],owner.bindings[id],4,owner.stream),
          "stage native member status");
  }
  for (size_t i=0;i<outputCount && ok_;++i) {
    size_t id=owner.outputs[i];
    ok_=ok(cuMemcpyDtoHAsync(host+owner.offsets[id],owner.bindings[id],outputs[i].bytes,owner.stream),
          "stage effectful native program output");
  }
  if (!nativeFrameDrain(owner,ok_)) return 1;
  std::string refused;
  for (size_t i=0;i<owner.statusIds.size();++i) {
    int32_t word=0;
    std::memcpy(&word,host+owner.offsets[owner.statusIds[i]],4);
    if (status) status[i]=word;
    if (word) {
      for (size_t stage=0;stage<owner.stages.size();++stage) {
        const auto &member=owner.stages[stage];
        if (member.buffers[member.operandCount-1]==owner.statusIds[i])
          refused="native program member "+std::to_string(stage)+" refused (status "+std::to_string(word)+")";
      }
    }
  }
  // A refused member leaves every caller output untouched; the uploaded copy
  // of an inout root may be partially written and is discarded with the call.
  if (!refused.empty()) {bad(refused.c_str());return 6;}
  for (size_t i=0;i<outputCount;++i)
    std::memcpy(outputs[i].data,host+owner.offsets[owner.outputs[i]],outputs[i].bytes);
  owner.resident=false;
  owner.generation=owner.arena->generation;
  return 0;
}
} // namespace
extern "C" int tessera_nvidia_native_frame_prepare_v1(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV1 *steps,size_t stageCount,uint64_t *handle) {
  return prepareNativeFrame(buffers,roles,count,steps,stageCount,nullptr,0,0,nullptr,handle);
}
extern "C" int tessera_nvidia_native_frame_prepare_v2(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV1 *steps,size_t stageCount,
    const uint8_t *rowBuffers,uint32_t rowRoot,int64_t rowBound,
    const TesseraNvidiaNativeFrameRowPlanV2 *plans,uint64_t *handle) {
  // An explicit v2 request must never degrade to static v1 preparation.
  if (!rowBuffers || !plans || rowBound<=0) {
    error.clear();if (handle) *handle=0;
    return bad("bounded native frame requires explicit row metadata");
  }
  return prepareNativeFrame(buffers,roles,count,steps,stageCount,rowBuffers,rowRoot,rowBound,plans,handle);
}
extern "C" int tessera_nvidia_native_frame_prepare_v3(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV1 *steps,size_t stageCount,
    TesseraNvidiaNativeShapeFunctionV3 shapeFunction,
    size_t rootWords,size_t planWords,uint64_t *handle) {
  if (!shapeFunction || !rootWords || !planWords) {
    error.clear();if (handle) *handle=0;
    return bad("native shape frame requires its compiled shape function");
  }
  return prepareNativeFrame(buffers,roles,count,steps,stageCount,nullptr,0,0,nullptr,
                            handle,shapeFunction,rootWords,planWords);
}
extern "C" int tessera_nvidia_native_frame_shapes_v3(uint64_t handle,
    const int64_t *dimensions,size_t rootWords,
    TesseraNvidiaMatmulHostView *active,size_t count) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  std::lock_guard<std::mutex> lock(mutex);
  try {
    auto found=nativeFrames.find(handle);
    if (found==nativeFrames.end()) return bad("invalid native frame handle");
    const auto &owner=*found->second;
    if (nativeFrameThreadIdentity()!=owner.thread || owner.poisoned ||
        !active || count!=owner.descriptors.size())
      return bad("native shape query ownership/output extent differs");
    std::vector<TesseraNvidiaMatmulHostView> descriptors;
    std::vector<NativeFrameStage> stages;
    if (!planNativeFrameShape(owner,dimensions,rootWords,descriptors,stages)) return 1;
    std::copy(descriptors.begin(),descriptors.end(),active);
    return 0;
  } catch (...) {return bad("native shape query failed");}
}
extern "C" int tessera_nvidia_native_frame_invoke_v1(uint64_t handle,
    const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    const TesseraNvidiaMatmulHostView *outputs,size_t outputCount) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  std::lock_guard<std::mutex> lock(mutex);
  try {return invokeNativeFrame(handle,roots,rootCount,nullptr,0,outputs,outputCount);}
  catch (...) {
    auto found=nativeFrames.find(handle);
    if (found!=nativeFrames.end()) {
      found->second->generation=0;nativeFrameDrain(*found->second,false);
    }
    return bad("native frame invocation failed");
  }
}
extern "C" int tessera_nvidia_native_frame_resident_v1(uint64_t handle,
    const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    const uint64_t *streams,size_t producerCount,
    const TesseraNvidiaMatmulHostView *outputs,size_t outputCount) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  if (!streams || !producerCount) return bad("resident native frame requires explicit producer streams");
  std::lock_guard<std::mutex> lock(mutex);
  try {return invokeNativeFrame(handle,roots,rootCount,streams,producerCount,outputs,outputCount);}
  catch (...) {
    auto found=nativeFrames.find(handle);
    if (found!=nativeFrames.end()) {
      found->second->generation=0;nativeFrameDrain(*found->second,false);
    }
    return bad("resident native frame invocation failed");
  }
}
extern "C" int tessera_nvidia_native_frame_profile_v1(uint64_t handle,int repeats,int captured,
    float *stageMs,size_t stageCount,float *programMs) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  std::lock_guard<std::mutex> lock(mutex);
  auto found=nativeFrames.find(handle);
  if (found==nativeFrames.end()) return bad("invalid native frame handle");
  auto &owner=*found->second;
  if (owner.effectful) return bad("effectful native frame profiling is not admitted");
  if (!stageMs || !programMs || stageCount!=owner.stages.size() ||
      repeats<1 || repeats>(captured?4096:1000000) || (captured!=0 && captured!=1) ||
      (captured && uint64_t(repeats)*stageCount>65536) ||
      !owner.generation || owner.generation!=owner.arena->generation)
    return bad("native frame profile requires its last completed frame and valid repeat count");
  if (!nativeFrameContext(owner)) return 1;
  try {
    ProducerEvents ordering;
    if (owner.resident) {
      for (size_t i=0;i<owner.roots.size();++i) {
        auto pointer=owner.bindings[owner.roots[i]];
        unsigned long long identity=0;
        if (!residentAllocation(pointer,owner.activeDescriptors[owner.roots[i]].bytes,owner.context) ||
            !ok(cuPointerGetAttribute(&identity,CU_POINTER_ATTRIBUTE_BUFFER_ID,pointer),
                "profile native root allocation identity") || identity!=owner.allocationIds[i])
          return bad("native frame profiled allocation was retired or replaced");
      }
      if (!ordering.wait(owner.context,owner.stream,owner.producerStreams.data(),owner.producerStreams.size())) {
        nativeFrameDrain(owner,false);return 1;
      }
    }
    float program=0;std::vector<float> stages(stageCount);
    bool status=measureLaunches(owner.stream,repeats,bool(captured),
        [&]() {return submitNativeFrame(owner);},&program);
    for (size_t i=0;i<stageCount && status;++i)
      status=measureLaunches(owner.stream,repeats,bool(captured),
          [&]() {return submitNativeFrameStage(owner,i);},&stages[i]);
    if (status) status=submitNativeFrame(owner);
    if (!nativeFrameDrain(owner,status)) {owner.generation=0;return 1;}
    std::memcpy(stageMs,stages.data(),stageCount*sizeof(float));*programMs=program;
    return 0;
  } catch (...) {owner.generation=0;nativeFrameDrain(owner,false);return bad("native frame profiling failed");}
}
extern "C" int tessera_nvidia_native_frame_stats_v1(uint64_t handle,uint64_t *values,size_t count) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  std::lock_guard<std::mutex> lock(mutex);
  auto found=nativeFrames.find(handle);
  if (found==nativeFrames.end() || !values || count!=6) return bad("invalid native frame stats request");
  auto &owner=*found->second;
  if (!nativeFrameContext(owner)) return 1;
  uint64_t result[]={owner.arena->capacity,owner.arena->allocations,owner.modules.size(),
      owner.stages.size(),owner.generation,owner.bytes};
  std::memcpy(values,result,sizeof(result));return 0;
}
extern "C" int tessera_nvidia_native_frame_close_v1(uint64_t handle) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  std::lock_guard<std::mutex> lock(mutex);
  auto found=nativeFrames.find(handle);
  if (found==nativeFrames.end()) return bad("invalid native frame handle");
  auto &owner=*found->second;
  if (nativeFrameThreadIdentity()!=owner.thread) return bad("native frame thread changed");
  unsigned long long identity=0;
  CUresult live=cuCtxGetId(owner.context,&identity);
  if (live==CUDA_SUCCESS && identity==owner.identity) {
    CUcontext previous=nullptr;
    if (!ok(cuCtxPushCurrent(owner.context),"close native frame context")) return 1;
    bool complete=ok(cuStreamSynchronize(owner.stream),"retire native frame readers");
    cuCtxPopCurrent(&previous);
    if (!complete) {owner.poisoned=true;return 1;}
  } else if (live!=CUDA_ERROR_CONTEXT_IS_DESTROYED && live!=CUDA_ERROR_INVALID_CONTEXT &&
             live!=CUDA_ERROR_DEINITIALIZED)
    return bad("native frame context retirement cannot be confirmed");
  nativeFrames.erase(found);return 0;
}
extern "C" int tessera_nvidia_native_frame_prepare_v4(
    const TesseraNvidiaMatmulHostView *buffers,const uint8_t *roles,size_t count,
    const TesseraNvidiaNativeFrameStepV4 *steps,size_t stageCount,
    const uint32_t *outputIds,size_t outputCount,uint64_t *handle) {
  error.clear();if (handle) *handle=0;
  if (getpid()!=process) return bad("native frame cannot cross fork");
  if (!handle) return bad("invalid effectful native frame metadata extent");
  std::lock_guard<std::mutex> lock(mutex);
  try {
    auto owner=std::make_unique<NativeFrameOwner>();
    if (int status=validateEffectfulMetadata(buffers,roles,count,steps,stageCount,
            outputIds,outputCount,*owner)) return status;
    return loadNativeFrame(owner,steps,stageCount,count,handle);
  } catch (...) {return bad("effectful native frame preparation failed");}
}
extern "C" int tessera_nvidia_native_frame_invoke_v4(uint64_t handle,
    const TesseraNvidiaMatmulHostView *roots,size_t rootCount,
    const TesseraNvidiaMatmulHostView *outputs,size_t outputCount,
    int32_t *status,size_t statusCount) {
  error.clear();if (getpid()!=process) return bad("native frame cannot cross fork");
  std::lock_guard<std::mutex> lock(mutex);
  try {return invokeEffectfulFrame(handle,roots,rootCount,outputs,outputCount,status,statusCount);}
  catch (...) {
    auto found=nativeFrames.find(handle);
    if (found!=nativeFrames.end()) {
      found->second->generation=0;nativeFrameDrain(*found->second,false);
    }
    return bad("effectful native frame invocation failed");
  }
}
