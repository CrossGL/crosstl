// vkrun: execute one SPIR-V dispatch or draw on the first Vulkan device the loader exposes.
// usage: vkrun <--draw|--draw-helper|--draw-mrt|--draw-depth|--draw-point> <vertex.spv> <fragment.spv> <fragment-entry> <output> [--vulkan-memory-model] [--geometry-shader]
//   Draw twelve triangle vertices, or one point for --draw-point, with vertex entry main and no descriptors.
//   The output contains one or two tightly packed 4x4 RGBA32F color images in location order.
//   --draw-helper checks Vulkan 1.3 helper invocation query support before drawing.
//   --draw-depth appends the 4x4 D32_SFLOAT depth attachment to a single color image.
//   --draw-stencil appends sixteen S8_UINT bytes. The first and last rows keep their clear values.
//   --draw-layers reads both layers of one color attachment, including the clear regions of each.
//   --draw-viewports reads one color image split between two side-by-side viewports.
//   --draw-views renders one pass into three views, leaving the last row of each image clear.
//   --draw-mesh runs one workgroup of a mesh shader, whose entry point is main too, in place of <vertex.spv>.
// usage: vkrun --draw-mesh-triangle <mesh.spv> <fragment.spv> <mesh-entry> <output> [--vulkan-memory-model] [--geometry-shader]
//   Each mesh workgroup emits one primitive. There is no vertex stage or input assembly.
//   --draw-mesh-points-lines places a point or a horizontal line away from pixel boundaries.
//   --draw-mesh-layers reads both framebuffer layers. --draw-mesh-viewports uses two disjoint scissors.
//   --draw-mesh-groups draws one workgroup on the left and two on the right, with no task stage.
//   --draw-mesh-payload adds a task module after <output>, with one or two task workgroups.
// usage: vkrun --draw-task <mesh.spv> <fragment.spv> <task-entry> <output> <task.spv> [--vulkan-memory-model]
//   --draw-task-groups launches a second group on the right. --draw-task-array passes two uints per group.
//   --draw-task-lanes has two invocations produce one array element each.
// usage: vkrun --evaluate-triangles <vertex.spv> <fragment.spv> <evaluation-entry> <output> <control.spv> <evaluation.spv> <geometry.spv> [--vulkan-memory-model]
//   --evaluate-quads and --evaluate-isolines take the same arguments. Each draw supplies four
//   three-point input patches. The control fixture determines the output count for each domain.
//   --control-triangles and --control-32 select a control entry instead. Both expect three output
//   points and capture the resulting triangle. The latter supplies 32 input points per patch.
// usage: vkrun --geometry-<input> <vertex.spv> <fragment.spv> <geometry-entry> <output> <geometry.spv> [--vulkan-memory-model]
//   Draw four primitives. Each invocation emits one point. A fixed fragment stage reads its position and reciprocal W.
//   --geometry-invocations blends the two overlapping points in geometry invocation order.
//   --geometry-feedback captures up to 16 clip positions from a geometry shader decorated for transform feedback.
//   --geometry-stream-zero and --geometry-stream-zero-feedback require explicit stream 0 operations.
//   --geometry-streams keeps the original rasterized point on stream zero.
//   --geometry-streams-feedback records four vertices per stream with independent trailing guards.
// usage: vkrun --capture-<mode> <vertex.spv> <fragment.spv> <vertex-entry> <output> <geometry.spv> [--vulkan-memory-model] [--draw-parameters]
//   Modes vertices and instances vary an index. Modes base-vertex, base-instance and draw-index require --draw-parameters.
//   Fixed stages (entry main) forward each position to a pixel in row two. The point-size, clip-distance and
//   cull-distance modes also capture a scalar in row three. All other pixels keep the clear color.
//
// usage: vkrun --draw-texture|--draw-shadow|--draw-projected-shadow <vertex.spv> <fragment.spv> <fragment-entry> <color>
//             0:inout:<input> 1:inout:<output> res:<manifest> --vulkan-memory-model
//   One fragment writes an RGBA32F sample (--draw-texture) or the result of a D32_SFLOAT
//   comparison (--draw-shadow) to output[0]. The 4x4 color image verifies the invocation
//   footprint. Each storage buffer has four words followed by a 32-word guard.
//   For --draw-projected-shadow only the input grows to five words (x, y, reference, q, bias).
//
// usage: vkrun --draw-samples <vertex.spv> <fragment.spv> <fragment-entry> <output> <extract.spv> [--vulkan-memory-model]
//   Draw the same triangles at four samples per pixel. A second subpass reads each sample into a separate
//   4x4 RGBA32F image. The output contains the four tightly packed images in sample-index order.
//   Use --draw-standard-samples instead for shaders which depend on Vulkan's standard sample locations.
//
// usage: vkrun --callable <raygen.spv> <callable.spv> <entry> <output> <audit> <seed> [--vulkan-memory-model] [--callee]
//   Launch one ray. By default <entry> selects the ray generator and callable index zero uses main.
//   With --callee, the ray generator uses main and <entry> selects the callable shader instead.
//   Set zero binding zero holds eight result words. Binding one gives only the callable access to a 34-word
//   log initialized with the seed (eight hexadecimal digits), a zero invocation count and 32 guard words.
//
// usage: vkrun --ray-miss <raygen.spv> <miss.spv> <miss-entry> <output> <audit> <seed> [--vulkan-memory-model]
//   The fixed ray generation entry main traces two rays against an inactive instance. Each selects its own
//   miss record containing four binary32 words. The hexadecimal seed and its sign vary the two records.
//   Bindings zero, one and two hold a 12-word output, the scene and a 34-word caller log respectively.
//
// usage: vkrun --ray-payload <raygen.spv> <miss.spv> <raygen-entry> <output> <audit> <seed> [--vulkan-memory-model]
//           [--scene-first] [--ray-query]
//   Trace one ray against the inactive instance. The miss shader's main entry receives the caller's payload,
//   logs the invocation at binding two and supplies a reply. Binding zero holds eight output words.
//   --scene-first swaps the scene and output bindings. --ray-query requests the optional RayQueryKHR capability.
//   Neither fixed miss stage nor caller uses inline data in the shader binding table.
//
// usage: vkrun <--ray-any|--ray-closest> <raygen.spv> <miss.spv> <entry> <output> <audit> <seed>
//             <any-hit.spv> <closest-hit.spv> [--vulkan-memory-model]
//   A single non-opaque triangle supplies two barycentric coordinates. Select the any-hit or
//   closest-hit entry respectively. The other hit shader records the intersection at binding two.
// usage: vkrun <--ray-report|--ray-attributes> <raygen.spv> <miss.spv> <entry> <output> <audit> <seed>
//             <intersection.spv> <closest-hit.spv> [--vulkan-memory-model] [--ray-query] [--reflect-instance]
//   Optionally reflect the instance through the box center (0, 0, 1). For --ray-attributes,
//   --indexed-hit varies the scene indices, or --dispatch-grid selects a ray in a 3D grid.
//   Only one scene option can be set.
//   Only one box lies on the ray. The second ray masks out every instance.
//   Select the intersection or closest-hit entry respectively. The other three stages use main.
//   The caller writes a 12-word result at binding zero. Only the fixed hit and miss stages
//   can see the 34-word audit buffer at binding two.
//
// usage: vkrun <module.spv> <entry> <gx> <gy> <gz> [<set>.]<binding>:<in|out|inout|uniform|addresses|uniform-addresses>:<file>[:<bytes>] ...
//              [push:<file>] [res:<manifest>] [readback:<file>] [spec0:<word>]
//   A buffer lives in descriptor set 0 unless its binding names another set. `in`/`out`/`inout` buffers are
//   storage buffers: for `in`/`inout` the file is uploaded, for `out`/`inout` the buffer is written back to the
//   same path (an `out` buffer needs :<bytes>). A `uniform` buffer is a uniform buffer uploaded from the file.
//   A storage or uniform buffer array binds consecutive elements as separate files, e.g. `1.7[0]:in:a 1.7[1]:in:b`.
//   Start at [0] and supply every element of the same descriptor type in order. Arrays exclude address tables.
//   An `addresses` buffer is a storage buffer that holds the 64-bit device address of every buffer, in the order of
//   the arguments; its file is not read. `uniform-addresses` binds the same table as a uniform buffer.
//   `spec0:<word>` overrides specialization ID 0 with eight hexadecimal digits (one 32-bit scalar).
//   Omit it to create the pipeline with the shader's defaults. The host checks the type and dispatch shape.
//   `push:<file>` pushes the file's first bytes, up to maxPushConstantsSize, as compute push constants at offset 0.
//   `res:<manifest>` binds images, samplers and texel buffers, one per manifest line:
//     <set> <binding> <VkDescriptorType> <count> <VkFormat> <VkImageType> <VkImageViewType> <width> <height>
//     <depth> <layers> <levels> <samples> <compares> <file>
//   where <file>, relative to the manifest, holds the texels of every one of the <count> descriptors, one after
//   another, each level by level (`-` for a sampler, and for a multisampled image, which is cleared to zero). Every
//   sampler filters to the nearest texel of the nearest level and repeats its coordinates; one that <compares>
//   passes when the reference is at most the texel.
//   `readback:<file>` returns all elements of one storage image binding or a single storage texel buffer after dispatch.
//   This requires one descriptor, one sample and one level. Use a separate output file.
//   Every feature the device supports is enabled but robust buffer and image access, so an out-of-bounds write
//   still reaches the guard words the host checks.
//   The driver is selected by the Vulkan loader (VK_DRIVER_FILES / VK_ICD_FILENAMES).
//   On success prints "ok gpu_ns=<n>" (timestamp-query delta, 0 if unsupported) followed by one
//   "key=value" line each for driver, driver_info, api and device. A missing device or optional capability
//   prints "unavailable <msg>" and exits with 3. Other failures print "error <msg>".
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VKRUN_UNAVAILABLE 3

#define CHECK(x)                                                         \
  do {                                                                   \
    VkResult r_ = (x);                                                   \
    if (r_ != VK_SUCCESS) {                                              \
      printf("error %s failed (%d)\n", #x, (int)r_);                     \
      exit(2);                                                           \
    }                                                                    \
  } while (0)

typedef struct {
  uint32_t set, binding, element;
  int array;
  int mode;  // 1 = in, 2 = out, 3 = inout
  int uniform, addresses;
  char path[1024];
  VkDeviceSize size;
  VkBuffer buf;
  VkDeviceMemory mem;
} Buf;

typedef struct {
  uint32_t set, binding, type, count, format, image_type, view_type, width, height, depth, layers, levels, samples,
      compares;
  char path[1200];
  VkDeviceSize element;  // bytes of one descriptor's texels, in every level
  VkImage *images;
  VkImageView *views;
  VkBuffer *texel_buffers, staging;
  VkBufferView *buffer_views;
  VkDeviceMemory readback_memory;
} Res;

static int is_image(uint32_t type) {
  return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
         type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
}

static VkImageSubresourceRange whole_image(const Res *r) {
  VkImageAspectFlags aspect = r->format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  return (VkImageSubresourceRange){aspect, 0, r->levels, 0, r->layers};
}

static VkExtent3D level_extent(const Res *r, uint32_t level) {
  uint32_t w = r->width >> level, h = r->height >> level, d = r->depth >> level;
  return (VkExtent3D){w ? w : 1, h ? h : 1, d ? d : 1};
}

static int is_texel_buffer(uint32_t type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
}

static void *read_file(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *d = malloc(len > 0 ? (size_t)len : 1);
  *n = fread(d, 1, (size_t)len, f);
  fclose(f);
  return d;
}

// OpCapability and OpExtension precede the rest of the SPIR-V module.
// Even a core vote instruction can appear in a module that declares the extension.
static int needs_subgroup_vote(const uint32_t *code, size_t size) {
  static const char extension[] = "SPV_KHR_subgroup_vote";
  const size_t count = size / sizeof *code;
  if (size % sizeof *code || count < 5 || code[0] != 0x07230203u) return 0;
  for (size_t i = 5; i < count;) {
    const size_t words = code[i] >> 16;
    const uint32_t op = code[i] & 0xffffu;
    if (!words || words > count - i) return 0;
    if (op == 17) { // OpCapability
      if (words == 2 && code[i + 1] == 4431) return 1; // SubgroupVoteKHR
    } else if (op == 10) { // OpExtension
      if ((words - 1) * sizeof *code >= sizeof extension &&
          !memcmp(code + i + 1, extension, sizeof extension)) return 1;
    } else {
      break;
    }
    i += words;
  }
  return 0;
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  printf("error no memory type with properties 0x%x\n", (unsigned)want);
  exit(2);
}

static VkDeviceMemory host_buffer(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage,
                                  const void *data, VkBuffer *out) {
  VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
  CHECK(vkCreateBuffer(dev, &bci, NULL, out));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, *out, &mr);
  VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size,
                              find_mem(pd, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
  VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) mai.pNext = &flags;
  VkDeviceMemory mem;
  CHECK(vkAllocateMemory(dev, &mai, NULL, &mem));
  CHECK(vkBindBufferMemory(dev, *out, mem, 0));
  void *mapped;
  CHECK(vkMapMemory(dev, mem, 0, size, 0, &mapped));
  memset(mapped, 0, (size_t)size);
  if (data) memcpy(mapped, data, (size_t)size);
  vkUnmapMemory(dev, mem);
  return mem;
}

// A set or binding must be decimal and leave room for its one-past count.
static int descriptor_index(const char *text, uint32_t *out) {
  if (!*text) return 0;
  uint64_t value = 0;
  for (; *text; text++) {
    if (*text < '0' || *text > '9') return 0;
    value = value * 10 + (*text - '0');
    if (value >= UINT32_MAX) return 0;
  }
  *out = (uint32_t)value;
  return 1;
}

// Parse [set.]binding or [set.]binding[element]. An explicit [0] starts an array.
static int buffer_binding(char *name, Buf *buf) {
  char *dot = strchr(name, '.');
  if (dot) {
    *dot++ = '\0';
    if (!descriptor_index(name, &buf->set)) return 0;
    name = dot;
  }
  char *element = strchr(name, '[');
  if (element) {
    *element++ = '\0';
    char *end = strchr(element, ']');
    if (!end || end[1]) return 0;
    *end = '\0';
    if (!descriptor_index(element, &buf->element)) return 0;
    buf->array = 1;
  }
  return descriptor_index(name, &buf->binding);
}

static Res *read_manifest(const char *path, int *n) {
  FILE *f = fopen(path, "r");
  if (!f) {
    printf("error cannot read %s\n", path);
    exit(1);
  }
  const char *slash = strrchr(path, '/');
  size_t dir = slash ? (size_t)(slash - path + 1) : 0;
  int cap = 8;
  Res *res = calloc((size_t)cap, sizeof *res);
  char name[1024];
  for (;;) {
    Res r = {0};
    char set[32], binding[32];
    int got = fscanf(f, "%31s %31s %u %u %u %u %u %u %u %u %u %u %u %u %1023[^\n]", set, binding, &r.type, &r.count,
                     &r.format, &r.image_type, &r.view_type, &r.width, &r.height, &r.depth, &r.layers, &r.levels,
                     &r.samples, &r.compares, name);
    if (got == EOF) break;
    if (got != 15 || !descriptor_index(set, &r.set) || !descriptor_index(binding, &r.binding) ||
        !r.count || !r.levels || r.type > VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER || dir + strlen(name) >= sizeof r.path) {
      printf("error bad resource line %d in %s\n", *n + 1, path);
      exit(1);
    }
    if (strcmp(name, "-")) {
      memcpy(r.path, path, dir);
      strcpy(r.path + dir, name);
    }
    if (*n == cap) res = realloc(res, (size_t)(cap *= 2) * sizeof *res);
    res[(*n)++] = r;
  }
  fclose(f);
  return res;
}

// The fragment reflection checks the exact pair for each source and translation.
// Reject any manifest outside those layouts before creating a descriptor set.
static int sample_resources(const Res *res, int count, int shadow) {
  uint32_t image = 0, sampler = 0;
  uint32_t format = shadow ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT;
  if (count != 1 && count != 2) return 0;
  if (shadow && count != 2) return 0;
  for (int j = 0; j < count; ++j) {
    const Res *r = &res[j];
    if (r->set || r->count != 1 || r->compares != (uint32_t)shadow) return 0;
    if (r->type == VK_DESCRIPTOR_TYPE_SAMPLER) {
      if (*r->path || count != 2) return 0;
      if (shadow && (r->format || r->image_type || r->view_type || r->width != 1 || r->height != 1 ||
                     r->depth != 1 || r->layers != 1 || r->samples != 1 || r->levels != 1)) return 0;
      sampler = r->binding;
      continue;
    }
    if (r->type != (count == 1 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
        !*r->path || r->format != format || r->image_type != VK_IMAGE_TYPE_2D ||
        r->view_type != VK_IMAGE_VIEW_TYPE_2D || r->width != 4 || r->height != 4 || r->depth != 1 ||
        r->layers != 1 || r->samples != 1 || r->levels != 2) return 0;
    image = r->binding;
  }
  if (count == 1) return image == 8;
  return (image == 8 && (sampler == 9 || (!shadow && sampler == 2))) || (image == 2 && sampler == 3);
}

// Create the images and texel buffers of `r`, with the staging buffer its images are copied from.
static void create_resource(VkPhysicalDevice pd, VkDevice dev, Res *r, int readback, int texture) {
  if (r->type == VK_DESCRIPTOR_TYPE_SAMPLER) return;
  size_t n = 0;
  unsigned char *data = r->path[0] ? read_file(r->path, &n) : NULL;
  if (r->samples > 1 ? data != NULL : !data || !n || n % r->count) {
    printf("error cannot read %u texel sets from %s\n", r->count, r->path);
    exit(1);
  }
  r->element = (VkDeviceSize)(n / r->count);
  if (texture) {
    const int shadow = r->format == VK_FORMAT_D32_SFLOAT;
    if (r->element != (4 * 4 + 2 * 2) * (shadow ? 1 : 4) * sizeof(float)) {
      printf("error expected two levels of a 4x4 texture\n");
      exit(1);
    }
    if (shadow) {
      for (size_t offset = 0; offset < n; offset += sizeof(float)) {
        float depth;
        memcpy(&depth, data + offset, sizeof depth);
        if (!(depth >= 0.0f && depth <= 1.0f)) {
          printf("error expected normalized depth samples\n");
          exit(1);
        }
      }
    }
  }
  VkFormatProperties fp;
  vkGetPhysicalDeviceFormatProperties(pd, (VkFormat)r->format, &fp);
  VkFormatFeatureFlags need = r->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE          ? VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT
                              : r->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ? VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT
                              : r->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ? VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT
                                                                                   : VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
  VkFormatFeatureFlags have = is_texel_buffer(r->type) ? fp.bufferFeatures : fp.optimalTilingFeatures;
  if ((have & need) != need) {
    printf("unavailable the device cannot use format %u for descriptor type %u\n", r->format, r->type);
    exit(VKRUN_UNAVAILABLE);
  }
  if (is_texel_buffer(r->type)) {
    r->texel_buffers = calloc(r->count, sizeof *r->texel_buffers);
    r->buffer_views = calloc(r->count, sizeof *r->buffer_views);
    VkBufferUsageFlags usage = r->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ? VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
                                                                                 : VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    for (uint32_t e = 0; e < r->count; e++) {
      VkDeviceMemory mem = host_buffer(pd, dev, r->element, usage, data + e * r->element, &r->texel_buffers[e]);
      if (readback) r->readback_memory = mem;
      VkBufferViewCreateInfo bvci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, r->texel_buffers[e],
                                     (VkFormat)r->format, 0, VK_WHOLE_SIZE};
      CHECK(vkCreateBufferView(dev, &bvci, NULL, &r->buffer_views[e]));
    }
    free(data);
    return;
  }
  if (data) {
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (readback) usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    r->readback_memory = host_buffer(pd, dev, (VkDeviceSize)n, usage, data, &r->staging);
  }
  free(data);
  r->images = calloc(r->count, sizeof *r->images);
  r->views = calloc(r->count, sizeof *r->views);
  int cube = r->view_type == VK_IMAGE_VIEW_TYPE_CUBE || r->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
  for (uint32_t e = 0; e < r->count; e++) {
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    ici.imageType = (VkImageType)r->image_type;
    ici.format = (VkFormat)r->format;
    ici.extent = level_extent(r, 0);
    ici.mipLevels = r->levels;
    ici.arrayLayers = r->layers;
    ici.samples = (VkSampleCountFlagBits)r->samples;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                (r->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT);
    if (readback) ici.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageFormatProperties limits;
    VkResult supported = vkGetPhysicalDeviceImageFormatProperties(pd, ici.format, ici.imageType, ici.tiling,
                                                                  ici.usage, ici.flags, &limits);
    if (supported != VK_SUCCESS && supported != VK_ERROR_FORMAT_NOT_SUPPORTED) {
      printf("error vkGetPhysicalDeviceImageFormatProperties failed (%d)\n", (int)supported);
      exit(2);
    }
    if (supported == VK_ERROR_FORMAT_NOT_SUPPORTED ||
        !(limits.sampleCounts & r->samples) || limits.maxMipLevels < r->levels || limits.maxArrayLayers < r->layers) {
      printf("unavailable the device creates no image of format %u, type %u, %u levels, %u layers and %u samples\n", r->format,
             r->image_type, r->levels, r->layers, r->samples);
      exit(VKRUN_UNAVAILABLE);
    }
    CHECK(vkCreateImage(dev, &ici, NULL, &r->images[e]));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, r->images[e], &mr);
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, find_mem(pd, mr.memoryTypeBits, 0)};
    VkDeviceMemory mem;
    CHECK(vkAllocateMemory(dev, &mai, NULL, &mem));
    CHECK(vkBindImageMemory(dev, r->images[e], mem, 0));
    VkImageViewCreateInfo ivci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = r->images[e];
    ivci.viewType = (VkImageViewType)r->view_type;
    ivci.format = (VkFormat)r->format;
    ivci.subresourceRange = whole_image(r);
    CHECK(vkCreateImageView(dev, &ivci, NULL, &r->views[e]));
  }
}

static VkImageLayout final_layout(const Res *r) {
  return r->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

// Record the copies of `r`'s texels into its images, or their clearing, with the layout transitions around them.
static void upload_resource(VkCommandBuffer cb, const Res *r, VkPipelineStageFlags stage) {
  if (!is_image(r->type)) return;
  for (uint32_t e = 0; e < r->count; e++) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = r->images[e];
    b.subresourceRange = whole_image(r);
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    if (r->samples > 1) {
      VkClearColorValue zero = {{0}};
      vkCmdClearColorImage(cb, r->images[e], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &b.subresourceRange);
    } else {
      VkDeviceSize texels = 0, offset = e * r->element;
      for (uint32_t l = 0; l < r->levels; l++) {
        VkExtent3D x = level_extent(r, l);
        texels += (VkDeviceSize)x.width * x.height * x.depth * r->layers;
      }
      for (uint32_t l = 0; l < r->levels; l++) {
        VkBufferImageCopy region = {0};
        region.bufferOffset = offset;
        region.imageSubresource = (VkImageSubresourceLayers){b.subresourceRange.aspectMask, l, 0, r->layers};
        region.imageExtent = level_extent(r, l);
        vkCmdCopyBufferToImage(cb, r->staging, r->images[e], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        offset += r->element / texels * region.imageExtent.width * region.imageExtent.height * region.imageExtent.depth *
                  r->layers;
      }
    }
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = final_layout(r);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, stage, 0, 0, NULL, 0, NULL, 1, &b);
  }
}

// After the timed dispatch, reuse the upload buffer for all images in descriptor order.
// A storage texel buffer already lives in host-visible memory.
static void download_resource(VkCommandBuffer cb, const Res *r) {
  if (r->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
    VkImageMemoryBarrier image = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image.subresourceRange = whole_image(r);
    image.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    image.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    // Include texels the shader never touched and wait for all reads of the upload buffer.
    image.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    image.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    VkBufferImageCopy region = {0};
    region.imageSubresource = (VkImageSubresourceLayers){image.subresourceRange.aspectMask, 0, 0, r->layers};
    region.imageExtent = level_extent(r, 0);
    for (uint32_t e = 0; e < r->count; e++) {
      image.image = r->images[e];
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &image);
      region.bufferOffset = e * r->element;
      vkCmdCopyImageToBuffer(cb, image.image, image.newLayout, r->staging, 1, &region);
    }
  }
  VkMemoryBarrier host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0, NULL);
}

static void write_memory(VkDevice dev, VkDeviceMemory mem, VkDeviceSize size, const char *path) {
  void *mapped;
  CHECK(vkMapMemory(dev, mem, 0, size, 0, &mapped));
  FILE *file = fopen(path, "wb");
  if (!file || fwrite(mapped, 1, (size_t)size, file) != (size_t)size || fclose(file) != 0) {
    printf("error cannot write %s\n", path);
    exit(1);
  }
  vkUnmapMemory(dev, mem);
}

// The probe has no descriptor set. Only the second subpass can read this attachment.
typedef struct {
  VkPipelineLayout layout;
  VkDescriptorSet set;
} SampleReader;

static SampleReader sample_reader(VkDevice dev, VkImageView image) {
  VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
  VkDescriptorSetLayoutCreateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &binding};
  VkDescriptorSetLayout set_layout;
  CHECK(vkCreateDescriptorSetLayout(dev, &info, NULL, &set_layout));
  VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
  VkDescriptorPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &size};
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &pool_info, NULL, &pool));
  SampleReader reader;
  VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &set_layout};
  CHECK(vkCreatePipelineLayout(dev, &layout, NULL, &reader.layout));
  VkDescriptorSetAllocateInfo alloc = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &set_layout};
  CHECK(vkAllocateDescriptorSets(dev, &alloc, &reader.set));
  VkDescriptorImageInfo view = {VK_NULL_HANDLE, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, reader.set, 0, 0, 1,
                                VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, &view};
  vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
  return reader;
}

typedef enum {
  DRAW_TILES, DRAW_POINT, DRAW_LAYERS, DRAW_VIEWPORTS, DRAW_VIEWS, DRAW_VERTICES, DRAW_INSTANCES,
  DRAW_BASE_VERTEX, DRAW_BASE_INSTANCE, DRAW_INDEX,
  DRAW_SIZE, DRAW_CLIP, DRAW_CULL, DRAW_STENCIL, DRAW_MESH, DRAW_MESH_TRIANGLE, DRAW_MESH_LAYERS, DRAW_MESH_VIEWPORTS, DRAW_MESH_GROUPS, DRAW_MESH_POINTS_LINES,
  DRAW_MESH_PAYLOAD, DRAW_TASK, DRAW_TASK_GROUPS, DRAW_TASK_ARRAY, DRAW_TASK_LANES
} DrawRoute;

static int task_probe(DrawRoute route) {
  return route == DRAW_TASK || route == DRAW_TASK_GROUPS ||
         route == DRAW_TASK_ARRAY || route == DRAW_TASK_LANES;
}

static int group_draw(DrawRoute route) {
  return route == DRAW_MESH_GROUPS || route == DRAW_MESH_PAYLOAD || route == DRAW_TASK_GROUPS;
}

static int mesh_probe(DrawRoute route) {
  if (task_probe(route)) return 0;
  return route == DRAW_MESH_TRIANGLE || route == DRAW_MESH_LAYERS ||
         route == DRAW_MESH_VIEWPORTS || group_draw(route) || route == DRAW_MESH_POINTS_LINES;
}

static int mesh_draw(DrawRoute route) { return route == DRAW_MESH || mesh_probe(route) || task_probe(route); }

typedef struct {
  const char *option;
  VkPrimitiveTopology topology;
  uint32_t vertices;
  int ordered_blend;
  int feedback;
  uint32_t streams;  // Explicit streams required. Zero means ordinary EmitVertex.
} GeometryInput;

static const GeometryInput *geometry_input(const char *option) {
  static const GeometryInput inputs[] = {
      {"--geometry-points", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 0, 0, 0},
      {"--geometry-invocations", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 1, 0, 0},
      {"--geometry-lines", VK_PRIMITIVE_TOPOLOGY_LINE_LIST, 2, 0, 0, 0},
      {"--geometry-triangles", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 3, 0, 0, 0},
      {"--geometry-lines-adjacency", VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY, 4, 0, 0, 0},
      {"--geometry-triangles-adjacency", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, 6, 0, 0, 0},
      {"--geometry-feedback", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 0, 1, 0},
      {"--geometry-stream-zero", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 0, 0, 1},
      {"--geometry-stream-zero-feedback", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 0, 1, 1},
      {"--geometry-streams", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 0, 0, 2},
      {"--geometry-streams-feedback", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 1, 0, 1, 2},
  };
  for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i)
    if (!strcmp(option, inputs[i].option)) return &inputs[i];
  return NULL;
}

typedef struct {
  const char *control;
  const char *evaluation;
  int control_probe;
  uint32_t input_points;
} PatchStages;

typedef struct {
  VkPipelineLayout layout;
  VkDescriptorSet set;
  const Res *resources;
  int count;
} TextureProbe;

typedef struct {
  uint32_t colors;
  int depth;
  DrawRoute route;
  int multisample;
  VkPipelineLayout reader;
  const char *geometry;
  const GeometryInput *primitive;
  PatchStages patch;
  const char *task;
  const TextureProbe *texture;
} DrawPass;

// The callee and triangle probes select symbols in single-entry modules. Check the
// exact validated bytes used to create each stage, before pipeline creation.
static int ray_entry(const VkShaderModuleCreateInfo *module, uint32_t model, const char *name) {
  const uint32_t *code = module->pCode;
  const size_t count = module->codeSize / sizeof(uint32_t);
  if (count < 5 || code[0] != 0x07230203u) return 0;
  int found = 0;
  for (size_t i = 5; i < count;) {
    const size_t words = code[i] >> 16;
    if (!words || words > count - i) return 0;
    if ((code[i] & 0xffffu) == 15) { // OpEntryPoint
      if (found || words < 4 || code[i + 1] != model) return 0;
      const char *entry = (const char *)(code + i + 3);
      if (!memchr(entry, 0, (words - 3) * sizeof(uint32_t)) || strcmp(entry, name)) return 0;
      found = 1;
    }
    i += words;
  }
  return found;
}

static VkShaderModule load_stage(VkDevice dev, const char *path, uint32_t i, uint32_t model, const char *entry) {
  VkShaderModule shader;
  VkShaderModuleCreateInfo module = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  module.pCode = read_file(path, &module.codeSize);
  if (!module.pCode || !module.codeSize || module.codeSize % 4) {
    printf("error invalid SPIR-V stage %u\n", i);
    exit(1);
  }
  if (model && !ray_entry(&module, model, entry)) {
    free((void *)module.pCode);
    printf("error mismatched %s pipeline entry at stage %u\n", i < 2 ? "callable" : "triangle", i);
    exit(1);
  }
  CHECK(vkCreateShaderModule(dev, &module, NULL, &shader));
  free((void *)module.pCode);
  return shader;
}

static VkShaderModule stage_module(VkDevice dev, const char *path, uint32_t i) {
  return load_stage(dev, path, i, 0, NULL);
}

static VkPipeline graphics_pipeline(VkDevice dev, const char *vertex_path, const char *fragment, const char *entry,
                                    VkRenderPass render, VkRect2D area, DrawPass pass) {
  const char *paths[] = {vertex_path, fragment, pass.task ? pass.task : pass.geometry,
                         pass.patch.control, pass.patch.evaluation};
  const int evaluate = pass.patch.evaluation != NULL;
  const int capture = pass.geometry && !pass.primitive && !evaluate;
  VkShaderStageFlagBits first = VK_SHADER_STAGE_VERTEX_BIT, companion = VK_SHADER_STAGE_GEOMETRY_BIT;
#ifdef VK_EXT_mesh_shader
  if (mesh_draw(pass.route)) first = VK_SHADER_STAGE_MESH_BIT_EXT;
  if (pass.task) companion = VK_SHADER_STAGE_TASK_BIT_EXT;
#endif
  const VkShaderStageFlagBits probe = pass.patch.control_probe ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
                                       : task_probe(pass.route) ? companion
                                       : evaluate ? VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
                                       : pass.primitive ? VK_SHADER_STAGE_GEOMETRY_BIT
                                       : (capture || mesh_probe(pass.route)) ? first : VK_SHADER_STAGE_FRAGMENT_BIT;
  const VkShaderStageFlagBits kinds[] = {first, VK_SHADER_STAGE_FRAGMENT_BIT,
                                         companion, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                         VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT};
  const uint32_t count = evaluate ? 5 : (pass.geometry || pass.task) ? 3 : 2;
  VkPipelineShaderStageCreateInfo stages[5] = {0};
  for (uint32_t i = 0; i < count; ++i) {
    stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[i].stage = kinds[i];
    stages[i].pName = kinds[i] == probe ? entry : "main";
    stages[i].module = stage_module(dev, paths[i], i);
  }
  const uint32_t windows = (pass.route == DRAW_VIEWPORTS || pass.route == DRAW_MESH_VIEWPORTS) ? 2 : 1;
  const uint32_t width = area.extent.width / windows;
  VkViewport viewport[2];
  VkRect2D scissors[2];
  for (uint32_t i = 0; i < windows; ++i) {
    viewport[i] = (VkViewport){(float)(i * width), 0, (float)width, (float)area.extent.height, 0, 1};
    scissors[i] = (VkRect2D){{(int32_t)(i * width), 0}, {width, area.extent.height}};
  }
  // Texture probes store to a constant index. Only one invocation may commit stores.
  if (pass.texture) scissors[0].extent = (VkExtent2D){1, 1};
  // Map (0,0), (1,0), (0,1) to (1,1), (4,1), (1,3). Keep all
  // sample centers strictly off the triangle edges and leave 13 clear pixels.
  if (mesh_probe(pass.route)) {
    // For two viewports, translate the covered triangle one pixel left
    // or right. A wrong index draws in the other half of the image.
    for (uint32_t i = 0; i < windows; ++i) {
      float x = windows == 1 ? -2 : (i ? -1 : -3);
      viewport[i] = (VkViewport){x, -1, 6, 4, 0, 1};
    }
  }
  // Put the first point at (1.25,1.5). A line ends beyond the right
  // edge at (4.25,1.5), covering the last three sample centers in row 1.
  if (pass.route == DRAW_MESH_POINTS_LINES) viewport[0] = (VkViewport){-1.75f, -0.5f, 6, 4, 0, 1};
  // At WorkgroupId.x = 1 the vertices land at (1,1), (5,1), (1,3).
  // Two sample centers in each half would be covered. No sample lies on an edge.
  if (group_draw(pass.route) && !task_probe(pass.route)) viewport[0] = (VkViewport){-3, -1, 8, 4, 0, 1};
  if (pass.route == DRAW_VIEWS) scissors[0].extent.height -= 1;
  if (pass.route == DRAW_STENCIL) {
    scissors[0].offset.y = 1;
    scissors[0].extent.height -= 2;
  }
  VkPipelineViewportStateCreateInfo viewports = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, windows,
                                                 viewport, windows, scissors};
  VkPipelineVertexInputStateCreateInfo vertex = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = evaluate ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
                      : pass.primitive ? pass.primitive->topology
                      : (pass.route == DRAW_POINT || capture) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                                               : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkVertexInputBindingDescription binding = {0, 4 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX};
  VkVertexInputAttributeDescription attribute = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
  const VkDynamicState scissor = VK_DYNAMIC_STATE_SCISSOR;
  VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                              NULL, 0, 1, &scissor};
  if (capture) {
    if (pass.route == DRAW_INSTANCES || pass.route == DRAW_BASE_INSTANCE)
      binding.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
    vertex.vertexBindingDescriptionCount = vertex.vertexAttributeDescriptionCount = 1;
    vertex.pVertexBindingDescriptions = &binding;
    vertex.pVertexAttributeDescriptions = &attribute;
  }
  VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
  raster.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo samples = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  samples.rasterizationSamples = pass.multisample ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
  if (pass.multisample) {
    // One invocation per covered sample, including probes which only access SampleMask.
    samples.sampleShadingEnable = VK_TRUE;
    samples.minSampleShading = 1.0f;
  }
  VkPipelineColorBlendAttachmentState blend[4] = {0};
  for (uint32_t i = 0; i < pass.colors; ++i)
    blend[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                             VK_COLOR_COMPONENT_A_BIT;
  if (pass.primitive && pass.primitive->ordered_blend) {
    // The points overlap after perspective division. Each one contributes
    // its own color plus the previous color scaled by this point's 1/W.
    blend[0].blendEnable = VK_TRUE;
    blend[0].srcColorBlendFactor = blend[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend[0].dstColorBlendFactor = blend[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend[0].colorBlendOp = blend[0].alphaBlendOp = VK_BLEND_OP_ADD;
  }
  VkPipelineColorBlendStateCreateInfo colors = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  colors.attachmentCount = pass.colors;
  colors.pAttachments = blend;
  VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  VkGraphicsPipelineCreateInfo pipeline = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  if (pass.reader) {
    pipeline.subpass = 1;
    pipeline.layout = pass.reader;
  } else if (pass.texture) {
    pipeline.layout = pass.texture->layout;
  } else {
    CHECK(vkCreatePipelineLayout(dev, &layout, NULL, &pipeline.layout));
  }
  VkPipelineTessellationStateCreateInfo tess = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
  tess.patchControlPoints = pass.patch.input_points;
  if (evaluate) pipeline.pTessellationState = &tess;
  pipeline.renderPass = render;
  pipeline.stageCount = count;
  if (capture || group_draw(pass.route)) pipeline.pDynamicState = &dynamic;
  pipeline.pStages = stages;
  if (!mesh_draw(pass.route)) {
    pipeline.pVertexInputState = &vertex;
    pipeline.pInputAssemblyState = &assembly;
  }
  pipeline.pViewportState = &viewports;
  pipeline.pRasterizationState = &raster;
  pipeline.pMultisampleState = &samples;
  pipeline.pColorBlendState = &colors;
  VkPipelineDepthStencilStateCreateInfo depth_state = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  if (pass.depth) {
    depth_state.depthTestEnable = depth_state.depthWriteEnable = VK_TRUE;
    depth_state.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    pipeline.pDepthStencilState = &depth_state;
  } else if (pass.route == DRAW_STENCIL) {
    // Both windings replace the stencil with the fragment output. Keep
    // the fixed-function reference distinct from both the clear and probe values.
    depth_state.stencilTestEnable = VK_TRUE;
    depth_state.front = depth_state.back = (VkStencilOpState){
        VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xff, 0xff, 0x5a};
    pipeline.pDepthStencilState = &depth_state;
  }
  VkPipeline pipe;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipeline, NULL, &pipe));
  return pipe;
}

static void require_draw_format(VkPhysicalDevice pd, VkFormat format, VkFormatFeatureFlags attachment,
                                VkImageUsageFlags usage, VkSampleCountFlagBits samples, uint32_t layers, const char *name) {
  VkFormatProperties formats;
  vkGetPhysicalDeviceFormatProperties(pd, format, &formats);
  VkFormatFeatureFlags needed = attachment;
  if (usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) needed |= VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
  if ((formats.optimalTilingFeatures & needed) != needed) {
    printf("unavailable %s attachment readback\n", name);
    exit(VKRUN_UNAVAILABLE);
  }
  VkImageFormatProperties supported;
  if (vkGetPhysicalDeviceImageFormatProperties(pd, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0,
                                                &supported) != VK_SUCCESS ||
      !(supported.sampleCounts & samples) || supported.maxArrayLayers < layers) {
    printf("unavailable %s-sample %s rendering on %u layer(s)\n",
           samples == VK_SAMPLE_COUNT_1_BIT ? "single" : "four", name, layers);
    exit(VKRUN_UNAVAILABLE);
  }
}

// An optional second row records one more built-in supplied by the preceding vertex stage.
static int capture_extra(DrawRoute route) {
  return route == DRAW_SIZE || route == DRAW_CLIP || route == DRAW_CULL;
}

// Vulkan primitive order is increasing vertex or instance number. With strict rasterization order,
// no blending and a full triangle per input point, the last position in each draw reaches its pixel.
// Vary only the count for relative indices. Explicit draw parameters instead exercise nonzero origins
// or a list of indirect draws with independent draw and vertex indices.
static void capture_positions(VkPhysicalDevice pd, VkDevice dev, VkCommandBuffer cb, DrawRoute route) {
  const float positions[4][4] = {
      {-0.75f, 0.25f, 0.5f, 1.0f}, {0.125f, -0.375f, 0.75f, 1.5f},
      {0.5f, 0.875f, 0.25f, 2.0f}, {-0.25f, -0.625f, 1.0f, 0.75f},
  };
  VkBuffer buffer;
  host_buffer(pd, dev, sizeof(positions), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, positions, &buffer);
  VkDeviceSize offset = 0;
  vkCmdBindVertexBuffers(cb, 0, 1, &buffer, &offset);
  // Decreasing vertex counts put the final position at vertex 3 - DrawIndex. Keeping firstInstance
  // zero avoids requiring drawIndirectFirstInstance. All commands fit the same four-element buffer.
  VkBuffer indirect = VK_NULL_HANDLE;
  if (route == DRAW_INDEX) {
    const VkDrawIndirectCommand draws[] = {{4, 1, 0, 0}, {3, 1, 0, 0}, {2, 1, 0, 0}, {1, 1, 0, 0}};
    host_buffer(pd, dev, sizeof(draws), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, draws, &indirect);
  }
  // At pixel two, draw two vertices or instances from base one. Its final index differs from its base.
  const uint32_t bases[] = {0, 1, 1, 3};
  for (uint32_t i = 0; i < 4; ++i) {
    VkRect2D pixel = {{(int32_t)i, 1}, {1, capture_extra(route) ? 2u : 1u}};
    vkCmdSetScissor(cb, 0, 1, &pixel);
    if (route == DRAW_INDEX)
      vkCmdDrawIndirect(cb, indirect, 0, i + 1, sizeof(VkDrawIndirectCommand));
    else if (route == DRAW_BASE_VERTEX)
      vkCmdDraw(cb, i + 1 - bases[i], 1, bases[i], 0);
    else if (route == DRAW_BASE_INSTANCE)
      vkCmdDraw(cb, 1, i + 1 - bases[i], 0, bases[i]);
    else if (route == DRAW_INSTANCES)
      vkCmdDraw(cb, 1, i + 1, 0, 0);
    else
      vkCmdDraw(cb, i + 1, 1, 0, 0);
  }
}

typedef struct {
  VkDeviceMemory positions;
  PFN_vkCmdBeginTransformFeedbackEXT begin;
  PFN_vkCmdEndTransformFeedbackEXT end;
} PositionFeedback;

static PositionFeedback capture_emissions(VkPhysicalDevice pd, VkDevice dev, VkCommandBuffer cb, int streams) {
  PositionFeedback feedback;
  PFN_vkCmdBindTransformFeedbackBuffersEXT bind_xfb =
      (PFN_vkCmdBindTransformFeedbackBuffersEXT)vkGetDeviceProcAddr(dev, "vkCmdBindTransformFeedbackBuffersEXT");
  feedback.begin = (PFN_vkCmdBeginTransformFeedbackEXT)vkGetDeviceProcAddr(dev, "vkCmdBeginTransformFeedbackEXT");
  feedback.end = (PFN_vkCmdEndTransformFeedbackEXT)vkGetDeviceProcAddr(dev, "vkCmdEndTransformFeedbackEXT");
  if (!bind_xfb || !feedback.begin || !feedback.end) {
    printf("unavailable missing Vulkan transform feedback commands\n");
    exit(VKRUN_UNAVAILABLE);
  }
  // Four input points, up to four captured vertices per point. Check
  // sentinel words in every slot unused by the selected topology.
  VkBuffer capture;
  VkDeviceSize offset = 0;
  float guards[64];
  for (int j = 0; j < 64; ++j) guards[j] = -99.0f;
  feedback.positions = host_buffer(pd, dev, sizeof guards, VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT,
                                   guards, &capture);
  if (streams) {
    // Bind two disjoint halves. Each stream has four data slots and four
    // trailing guards. A missing or duplicate vertex changes the readback.
    const VkDeviceSize half = sizeof guards / 2;
    const VkBuffer buffers[] = {capture, capture};
    const VkDeviceSize offsets[] = {0, half};
    const VkDeviceSize sizes[] = {half, half};
    bind_xfb(cb, 0, 2, buffers, offsets, sizes);
  } else {
    bind_xfb(cb, 0, 1, &capture, &offset, NULL);
  }
  return feedback;
}

// The multisample variant uses four single-sample outputs and one four-sample color input.
static void draw(VkPhysicalDevice pd, VkDevice dev, VkQueue queue, uint32_t qfi, const char *vertex_path,
                 const char *fragment, const char *entry, const char *output, uint32_t colors, int depth, DrawRoute route,
                 const char *unpack, const char *geometry, const GeometryInput *primitive, PatchStages patch,
                 const char *task, const TextureProbe *texture) {
  const VkExtent3D extent = {4, 4, 1};
  const VkDeviceSize plane = sizeof(float) * extent.width * extent.height;
  const uint32_t outputs = unpack ? 4 : colors;
  const int stencil = route == DRAW_STENCIL;
  const uint32_t planes = outputs + depth + stencil;
  const int multiview = route == DRAW_VIEWS;
  const uint32_t layers = multiview ? 3 : ((route == DRAW_LAYERS || route == DRAW_MESH_LAYERS) ? 2 : 1);
  const VkDeviceSize size = plane * (4 * outputs + depth) * layers + (stencil ? extent.width * extent.height : 0);
  const uint32_t count = planes + (unpack != NULL);
  const VkFormat color_format = VK_FORMAT_R32G32B32A32_SFLOAT;
  const VkFormat ds_format = stencil ? VK_FORMAT_S8_UINT : VK_FORMAT_D32_SFLOAT;
  const VkImageAspectFlags ds_aspect = stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
  const VkImageUsageFlags color_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const VkImageUsageFlags depth_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const VkImageUsageFlags multisample_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
  VkFormatFeatureFlags attachment = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
  if (primitive && primitive->ordered_blend) attachment |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
  require_draw_format(pd, color_format, attachment, color_usage, VK_SAMPLE_COUNT_1_BIT, layers, "RGBA32F color");
  if (unpack)
    require_draw_format(pd, color_format, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, multisample_usage,
                        VK_SAMPLE_COUNT_4_BIT, 1, "RGBA32F input");
  if (depth || stencil)
    require_draw_format(pd, ds_format, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT, depth_usage,
                        VK_SAMPLE_COUNT_1_BIT, 1, stencil ? "S8_UINT stencil" : "D32_SFLOAT depth");
  VkImage images[5];
  VkDeviceMemory memory[5];
  VkImageView views[5];
  VkAttachmentDescription attachments[5] = {0};
  VkAttachmentReference refs[5];
  VkClearValue clear[5];
  for (uint32_t i = 0; i < count; ++i) {
    VkImageCreateInfo image = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    const int is_ds = (depth || stencil) && i == outputs;
    const int multisample = i == planes;
    image.format = is_ds ? ds_format : color_format;
    image.extent = extent;
    image.mipLevels = 1;
    image.arrayLayers = layers;
    image.samples = multisample ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
    image.usage = multisample ? multisample_usage : (is_ds ? depth_usage : color_usage);
    CHECK(vkCreateImage(dev, &image, NULL, &images[i]));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, images[i], &req);
    VkMemoryAllocateInfo alloc = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
                                   find_mem(pd, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    CHECK(vkAllocateMemory(dev, &alloc, NULL, &memory[i]));
    CHECK(vkBindImageMemory(dev, images[i], memory[i], 0));
    VkImageViewCreateInfo view = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = images[i];
    view.viewType = layers == 1 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    view.format = image.format;
    VkImageAspectFlags aspect = is_ds ? ds_aspect : VK_IMAGE_ASPECT_COLOR_BIT;
    view.subresourceRange = (VkImageSubresourceRange){aspect, 0, 1, 0, layers};
    CHECK(vkCreateImageView(dev, &view, NULL, &views[i]));
    attachments[i].format = image.format;
    attachments[i].samples = image.samples;
    attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[i].storeOp = multisample ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
    attachments[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[i].finalLayout = multisample ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                              : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    if (is_ds) {
      if (stencil) {
        attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
      }
      refs[i] = (VkAttachmentReference){i, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
      clear[i].depthStencil = (VkClearDepthStencilValue){1.0f, 0xa5};
    } else {
      // The four-sample input follows four readback planes, so its clear color starts at -51.
      refs[i] = (VkAttachmentReference){i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
      for (int c = 0; c < 4; ++c) clear[i].color.float32[c] = -11.0f - 10.0f * i - c;
    }
  }
  VkSubpassDescription subpasses[2] = {0};
  subpasses[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpasses[0].colorAttachmentCount = colors;
  subpasses[0].pColorAttachments = unpack ? &refs[planes] : refs;
  // Make the final attachment writes and layout transitions visible to the image copies.
  VkSubpassDependency barrier = {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                 VK_ACCESS_TRANSFER_READ_BIT, 0};
  if (depth || stencil) {
    subpasses[0].pDepthStencilAttachment = &refs[colors];
    barrier.srcStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    barrier.srcAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  }
  VkSubpassDependency barriers[2] = {barrier};
  VkAttachmentReference input = {planes, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  if (unpack) {
    // Keep samples distinct. subpassLoad reads the exact same (x, y) with a fixed sample index.
    barriers[0].srcSubpass = 1;
    // The input attachment's layout transition also precedes its final store, even with DONT_CARE.
    barriers[1] = (VkSubpassDependency){
        0, 1, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_DEPENDENCY_BY_REGION_BIT};
    subpasses[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpasses[1].inputAttachmentCount = 1;
    subpasses[1].pInputAttachments = &input;
    subpasses[1].colorAttachmentCount = outputs;
    subpasses[1].pColorAttachments = refs;
  }
  const uint32_t stages = unpack ? 2 : 1;
  VkRenderPassCreateInfo pass = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, NULL, 0, count, attachments, stages,
                                 subpasses, stages, barriers};
  // A multiview render pass broadcasts the same primitives to each active
  // view. The mask selects the array layers and the framebuffer has one layer.
  const uint32_t mask = (1u << layers) - 1;
  VkRenderPassMultiviewCreateInfo views_info = {VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO};
  if (multiview) {
    views_info.subpassCount = 1;
    views_info.pViewMasks = &mask;
    pass.pNext = &views_info;
  }
  VkRenderPass render;
  CHECK(vkCreateRenderPass(dev, &pass, NULL, &render));
  VkFramebufferCreateInfo fbi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, render, count, views,
                                 extent.width, extent.height, multiview ? 1u : layers};
  VkFramebuffer frame;
  CHECK(vkCreateFramebuffer(dev, &fbi, NULL, &frame));
  VkRect2D area = {{0, 0}, {extent.width, extent.height}};
  DrawPass probe = {colors, depth, route, unpack != NULL, VK_NULL_HANDLE, geometry, primitive, patch, task, texture};
  VkPipeline pipe = graphics_pipeline(dev, vertex_path, fragment, entry, render, area, probe);
  SampleReader reader = {0};
  VkPipeline reader_pipe = VK_NULL_HANDLE;
  if (unpack) {
    reader = sample_reader(dev, views[planes]);
    DrawPass extract = {.colors = outputs, .reader = reader.layout};
    reader_pipe = graphics_pipeline(dev, vertex_path, unpack, "main", render, area, extract);
  }

  VkBuffer buffer;
  VkDeviceMemory readback = host_buffer(pd, dev, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, NULL, &buffer);
  VkCommandPoolCreateInfo pool = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfi};
  VkCommandPool cp;
  CHECK(vkCreateCommandPool(dev, &pool, NULL, &cp));
  VkCommandBufferAllocateInfo alloc = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cp,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(dev, &alloc, &cb));
  VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CHECK(vkBeginCommandBuffer(cb, &begin));
  VkRenderPassBeginInfo start = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, render, frame, area, count, clear};
  PositionFeedback feedback = {0};
  if (primitive && primitive->feedback) feedback = capture_emissions(pd, dev, cb, primitive->streams == 2);
  if (texture)
    for (int i = 0; i < texture->count; ++i)
      upload_resource(cb, &texture->resources[i], VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  vkCmdBeginRenderPass(cb, &start, VK_SUBPASS_CONTENTS_INLINE);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
  if (texture) {
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, texture->layout, 0, 1, &texture->set, 0, NULL);
    vkCmdDraw(cb, 3, 1, 0, 0);
  } else if (mesh_draw(route)) {
#ifdef VK_EXT_mesh_shader
    PFN_vkCmdDrawMeshTasksEXT emit = (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(dev, "vkCmdDrawMeshTasksEXT");
    if (!emit) {
      printf("unavailable the device exposes no mesh draw command\n");
      exit(VKRUN_UNAVAILABLE);
    }
    if (group_draw(route)) {
      // Only the right half sees group one. The task reader draws
      // a row per payload. Group zero in the mesh probes covers no pixels.
      for (uint32_t i = 0; i < 2; ++i) {
        VkRect2D half = {{(int32_t)(2 * i), 0}, {2, 4}};
        vkCmdSetScissor(cb, 0, 1, &half);
        emit(cb, i + 1, 1, 1);
      }
    } else {
      emit(cb, 1, 1, 1);
    }
#endif
  } else if (patch.evaluation) {
    vkCmdDraw(cb, 4 * patch.input_points, 1, 0, 0);
  } else if (primitive) {
    if (feedback.begin) feedback.begin(cb, 0, 0, NULL, NULL);
    vkCmdDraw(cb, 4 * primitive->vertices, 1, 0, 0);
    if (feedback.end) feedback.end(cb, 0, 0, NULL, NULL);
  } else if (geometry) {
    capture_positions(pd, dev, cb, route);
  } else {
    // The vertex fixture draws one four-pixel point or two quads with opposite winding.
    vkCmdDraw(cb, route == DRAW_POINT ? 1 : 12, 1, 0, 0);
  }
  if (unpack) {
    vkCmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, reader_pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, reader.layout, 0, 1, &reader.set, 0, NULL);
    // Instance 1 always covers the whole attachment, even when the first
    // pass only covered the edges of a few pixels for centroid interpolation.
    vkCmdDraw(cb, 12, 1, 0, 1);
  }
  vkCmdEndRenderPass(cb);
  if (texture) {
    VkMemoryBarrier stores = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &stores, 0, NULL, 0, NULL);
  }
  if (feedback.positions) {
    VkMemoryBarrier xfb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                           VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &xfb, 0, NULL, 0, NULL);
  }
  for (uint32_t i = 0; i < planes; ++i) {
    VkBufferImageCopy copy = {0};
    // Depth or stencil follows a full RGBA32F image. Array layers occupy consecutive planes.
    copy.bufferOffset = i * 4 * plane * layers;
    VkImageAspectFlags aspect = i == outputs ? ds_aspect : VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource = (VkImageSubresourceLayers){aspect, 0, 0, layers};
    copy.imageExtent = extent;
    vkCmdCopyImageToBuffer(cb, images[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
  }
  VkMemoryBarrier host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0, NULL);
  CHECK(vkEndCommandBuffer(cb));
  VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cb;
  CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
  CHECK(vkQueueWaitIdle(queue));
  write_memory(dev, feedback.positions ? feedback.positions : readback, size, output);
}

static int finish(VkPhysicalDevice pd, VkPhysicalDeviceProperties props, double gpu_ns) {
  VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  if (props.apiVersion >= VK_API_VERSION_1_2) {
    VkPhysicalDeviceProperties2 props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
    vkGetPhysicalDeviceProperties2(pd, &props2);
  }
  printf("ok gpu_ns=%.0f\n", gpu_ns);
  printf("driver=%s\n", driver.driverName[0] ? driver.driverName : "unknown");
  printf("driver_info=%s\n", driver.driverInfo);
  printf("api=%u.%u.%u\n", VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
         VK_API_VERSION_PATCH(props.apiVersion));
  printf("device=%s\n", props.deviceName);
  return 0;
}

static VkDeviceSize align_bytes(VkDeviceSize count, VkDeviceSize align) { return (count + align - 1) & ~(align - 1); }

// Keep each acceleration structure and its input, storage and scratch
// buffers alive until the queue has finished using them.
typedef struct {
  VkBuffer buffers[3];
  VkDeviceMemory memory[3];
  VkAccelerationStructureKHR handle;
  PFN_vkDestroyAccelerationStructureKHR destroy;
} RayLevel;

// The selected box is the last primitive of the last geometry in the last instance.
enum { HIT_INSTANCES = 3, HIT_GEOMETRIES = 5, HIT_BOXES = 7 };

typedef struct {
  uint32_t custom, instance, geometry, primitive;
} HitIndices;

static int build_level(VkPhysicalDevice pd, VkDevice dev, VkCommandBuffer cb, PFN_vkGetBufferDeviceAddress address,
                       const VkAccelerationStructureInstanceKHR *instance, HitIndices hit, int triangle, RayLevel *scene) {
  PFN_vkGetAccelerationStructureBuildSizesKHR sizes =
      (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
  PFN_vkCreateAccelerationStructureKHR create =
      (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
  PFN_vkCmdBuildAccelerationStructuresKHR build =
      (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
  scene->destroy = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkDestroyAccelerationStructureKHR");
  if (!sizes || !create || !build || !scene->destroy) {
    printf("unavailable missing acceleration structure commands\n");
    return VKRUN_UNAVAILABLE;
  }
  VkPhysicalDeviceAccelerationStructurePropertiesKHR caps = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
  VkPhysicalDeviceProperties2 properties = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &caps};
  vkGetPhysicalDeviceProperties2(pd, &properties);
  const VkDeviceSize align = caps.minAccelerationStructureScratchOffsetAlignment;
  const uint32_t geometries = instance ? 1 : hit.geometry + 1;
  const uint32_t count = instance ? hit.instance + 1 : hit.primitive + 1;
  if (caps.maxInstanceCount < hit.instance + 1 || caps.maxGeometryCount < geometries ||
      (!instance && caps.maxPrimitiveCount < count + hit.geometry) ||
      !caps.maxDescriptorSetAccelerationStructures || !caps.maxPerStageDescriptorAccelerationStructures || !align) {
    printf("unavailable insufficient acceleration structure limits\n");
    return VKRUN_UNAVAILABLE;
  }
  // A vertical ray through the origin crosses this box at distances
  // [0.5, 1.5]. The procedural intersection reports distance 1.
  const VkAabbPositionsKHR box = {-0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 1.5f};
  // Earlier geometries reference just the first off-axis box. Only the final geometry
  // uses the entire array, so the primitive index is local to the selected geometry.
  VkAabbPositionsKHR boxes[HIT_BOXES];
  for (uint32_t i = 0; i < hit.primitive; i++)
    boxes[i] = (VkAabbPositionsKHR){4, 4, 4, 5, 5, 5};
  boxes[hit.primitive] = box;
  const VkBufferUsageFlags device_address = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const float vertices[3][3] = {{0, 0, 1}, {1, 0, 1}, {0, 1, 1}};
  const void *input_data = instance ? (const void *)instance : boxes;
  size_t input_bytes = count * (instance ? sizeof *instance : sizeof box);
  if (triangle) {
    input_data = vertices;
    input_bytes = sizeof vertices;
  }
  scene->memory[0] = host_buffer(pd, dev, input_bytes,
                                 device_address | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                 input_data, &scene->buffers[0]);
  VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, scene->buffers[0]};
  VkDeviceAddress input = address(dev, &ai);
  if (!input || input % (instance ? 16 : 8)) {
    printf("unavailable missing or misaligned acceleration structure input\n");
    return VKRUN_UNAVAILABLE;
  }
  VkAccelerationStructureGeometryKHR geometry = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  if (instance) {
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.data.deviceAddress = input;
  } else if (triangle) {
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geometry.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    geometry.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    geometry.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    geometry.geometry.triangles.vertexData.deviceAddress = input;
    geometry.geometry.triangles.vertexStride = sizeof vertices[0];
    geometry.geometry.triangles.maxVertex = 2;
    geometry.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
  } else {
    geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geometry.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    geometry.geometry.aabbs.data.deviceAddress = input;
    geometry.geometry.aabbs.stride = sizeof box;
  }
  VkAccelerationStructureBuildGeometryInfoKHR info = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  info.type = instance ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  VkAccelerationStructureGeometryKHR entries[HIT_GEOMETRIES];
  VkAccelerationStructureBuildRangeInfoKHR ranges[HIT_GEOMETRIES] = {0};
  uint32_t counts[HIT_GEOMETRIES];
  for (uint32_t i = 0; i < geometries; i++) {
    entries[i] = geometry;
    counts[i] = i + 1 == geometries ? count : 1;
    ranges[i].primitiveCount = counts[i];
  }
  info.geometryCount = geometries;
  info.pGeometries = entries;
  VkAccelerationStructureBuildSizesInfoKHR required = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  const VkAccelerationStructureBuildRangeInfoKHR *range = ranges;
  sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, counts, &required);
  if (!required.accelerationStructureSize || required.buildScratchSize > UINT64_MAX - align) {
    printf("unavailable invalid acceleration structure sizes\n");
    return VKRUN_UNAVAILABLE;
  }
  scene->memory[1] = host_buffer(pd, dev, required.accelerationStructureSize,
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | (instance ? 0 : device_address),
                                 NULL, &scene->buffers[1]);
  scene->memory[2] = host_buffer(pd, dev, required.buildScratchSize + align,
                                 device_address | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, NULL, &scene->buffers[2]);
  ai.buffer = scene->buffers[2];
  VkDeviceAddress scratch = address(dev, &ai);
  if (!scratch) {
    printf("unavailable missing acceleration structure scratch address\n");
    return VKRUN_UNAVAILABLE;
  }
  VkAccelerationStructureCreateInfoKHR config = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  config.type = info.type;
  config.buffer = scene->buffers[1];
  config.size = required.accelerationStructureSize;
  CHECK(create(dev, &config, NULL, &scene->handle));
  info.dstAccelerationStructure = scene->handle;
  info.scratchData.deviceAddress = align_bytes(scratch, align);
  build(cb, 1, &info, &range);
  VkMemoryBarrier ready = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                           VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
  // The top level reads the bottom level before either can be traced.
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       instance ? VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                                : VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       0, 1, &ready, 0, NULL, 0, NULL);
  return 0;
}

typedef struct {
  RayLevel top, bottom;
} RayScene;

static int build_scene(VkPhysicalDevice pd, VkDevice dev, VkCommandBuffer cb, PFN_vkGetBufferDeviceAddress address,
                       int has_hit, int triangle, int reflected, HitIndices hit, RayScene *scene) {
  if (hit.instance >= HIT_INSTANCES || hit.geometry >= HIT_GEOMETRIES || hit.primitive >= HIT_BOXES ||
      (triangle && (hit.instance || hit.geometry || hit.primitive))) {
    printf("error hit index out of range\n");
    return 1;
  }
  // A zero reference makes the instance inactive for the miss-only paths.
  VkAccelerationStructureInstanceKHR instance = {0};
  for (int i = 0; i < 3; i++)
    instance.transform.matrix[i][i] = reflected ? -1.0f : 1.0f;
  // Inversion through the box center preserves its bounds. Only points receive the translation.
  if (reflected) instance.transform.matrix[2][3] = 2.0f;
  instance.mask = 0xff;
  if (triangle) {
    VkFormatProperties format;
    vkGetPhysicalDeviceFormatProperties(pd, VK_FORMAT_R32G32B32_SFLOAT, &format);
    if (!(format.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR)) {
      printf("unavailable triangle position format\n");
      return VKRUN_UNAVAILABLE;
    }
  }
  if (has_hit) {
    PFN_vkGetAccelerationStructureDeviceAddressKHR location =
        (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");
    if (!location) {
      printf("unavailable missing acceleration structure address command\n");
      return VKRUN_UNAVAILABLE;
    }
    int status = build_level(pd, dev, cb, address, NULL, hit, triangle, &scene->bottom);
    if (status) return status;
    VkAccelerationStructureDeviceAddressInfoKHR ai = {
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, NULL, scene->bottom.handle};
    instance.instanceCustomIndex = hit.custom;
    instance.accelerationStructureReference = location(dev, &ai);
    if (!instance.accelerationStructureReference || instance.accelerationStructureReference % 256) {
      printf("unavailable missing or misaligned geometry address\n");
      return VKRUN_UNAVAILABLE;
    }
  }
  // Keep earlier instances visible to traversal but translate them off the ray.
  VkAccelerationStructureInstanceKHR instances[HIT_INSTANCES];
  instances[hit.instance] = instance;
  for (uint32_t i = 0; i < hit.instance; i++) {
    instances[i] = instance;
    instances[i].transform.matrix[0][3] = 8.0f + i;
    instances[i].instanceCustomIndex = 11 + i;
  }
  return build_level(pd, dev, cb, address, instances, hit, 0, &scene->top);
}

static void release_level(VkDevice dev, RayLevel *scene) {
  if (scene->handle) scene->destroy(dev, scene->handle, NULL);
  for (int i = 0; i < 3; i++) {
    vkDestroyBuffer(dev, scene->buffers[i], NULL);
    vkFreeMemory(dev, scene->memory[i], NULL);
  }
}

static void release_scene(VkDevice dev, RayScene *scene) {
  release_level(dev, &scene->top);
  release_level(dev, &scene->bottom);
}

typedef enum { RAY_NONE, RAY_CALLABLE, RAY_MISS, RAY_PAYLOAD, RAY_REPORT, RAY_ATTRIBUTES, RAY_ANY, RAY_CLOSEST } RayRoute;

static int triangle_ray(RayRoute route) {
  return route == RAY_ANY || route == RAY_CLOSEST;
}

static int procedural_ray(RayRoute route) {
  return route == RAY_REPORT || route == RAY_ATTRIBUTES;
}

typedef struct {
  int memory_model;
  int scene_first;
  int callee;
  int query;
  int reflected;
  int indexed;
  int grid;
  const char *candidate, *closest;
} RayOptions;

static const char *ray_kind(RayRoute route) {
  if (route == RAY_REPORT) return "intersection";
  if (route == RAY_ANY) return "any-hit";
  if (route == RAY_ATTRIBUTES || route == RAY_CLOSEST) return "closest-hit";
  if (route == RAY_PAYLOAD) return "payload";
  if (route == RAY_MISS) return "miss";
  return "callable";
}

static int run_ray_stages(VkPhysicalDevice pd, VkDevice dev, uint32_t qfi,
                          const VkPhysicalDeviceRayTracingPipelinePropertiesKHR *limits, const char *caller,
                          const char *entry, const char *secondary, const char *out_path, const char *witness_path,
                          uint32_t seed, RayRoute route, RayOptions options) {
  const int scene_first = options.scene_first;
  const int triangle = triangle_ray(route);
  const int has_hit = procedural_ray(route) || triangle;
  const int test_closest = route == RAY_ATTRIBUTES || route == RAY_CLOSEST;
  const VkShaderStageFlagBits candidate =
      triangle ? VK_SHADER_STAGE_ANY_HIT_BIT_KHR : VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
  const uint32_t group_count = has_hit ? 3u : 2u;
  const int miss = route == RAY_MISS;
  const int trace_scene = route != RAY_CALLABLE;
  VkExtent3D extent = {miss || has_hit ? 2u : 1u, 1, 1};
  if (options.grid) {
    extent = seed >> 31 ? (VkExtent3D){12, 10, 8} : (VkExtent3D){7, 9, 11};
    if (limits->maxRayDispatchInvocationCount < extent.width * extent.height * extent.depth) {
      printf("unavailable insufficient ray dispatch invocations\n");
      return VKRUN_UNAVAILABLE;
    }
  }
  // Only fixed stages have access to the independent trace buffer.
  const VkShaderStageFlagBits secondary_stage =
      trace_scene ? VK_SHADER_STAGE_MISS_BIT_KHR : VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  PFN_vkCmdTraceRaysKHR trace = (PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(dev, "vkCmdTraceRaysKHR");
  PFN_vkGetRayTracingShaderGroupHandlesKHR read_handles =
      (PFN_vkGetRayTracingShaderGroupHandlesKHR)vkGetDeviceProcAddr(dev, "vkGetRayTracingShaderGroupHandlesKHR");
  PFN_vkCreateRayTracingPipelinesKHR create =
      (PFN_vkCreateRayTracingPipelinesKHR)vkGetDeviceProcAddr(dev, "vkCreateRayTracingPipelinesKHR");
  PFN_vkGetBufferDeviceAddress address =
      (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(dev, "vkGetBufferDeviceAddress");
  if (!trace || !read_handles || !create || !address) {
    printf("unavailable missing %s pipeline commands\n", ray_kind(route));
    return VKRUN_UNAVAILABLE;
  }
  const VkDeviceSize alignment = limits->shaderGroupBaseAlignment;
  const size_t bytes = limits->shaderGroupHandleSize;
  const VkDeviceSize stride = align_bytes(bytes, limits->shaderGroupHandleAlignment);
  const VkDeviceSize secondary_stride = miss ? align_bytes(bytes + 16, limits->shaderGroupHandleAlignment) : stride;
  const VkDeviceSize secondary_size = miss ? 2 * secondary_stride : stride;
  // Align each region independently. The returned buffer address need not have the table base alignment.
  const VkDeviceSize gap = align_bytes(stride, alignment);
  HitIndices indices = {37, 0, 0, 0};
  if (options.indexed) indices = seed >> 31 ? (HitIndices){82, 2, 4, 6} : (HitIndices){37, 1, 3, 5};
  const VkDeviceSize hit_size = (indices.geometry + 1) * stride;
  const VkDeviceSize table_size = (group_count - 1) * gap + (has_hit ? hit_size : secondary_size);
  const VkDeviceSize allocation = alignment - 1 + table_size;
  VkQueue queue;
  vkGetDeviceQueue(dev, qfi, 0, &queue);
  VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfi};
  VkCommandPool commands;
  CHECK(vkCreateCommandPool(dev, &pci, NULL, &commands));
  VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, commands,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
  VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
  CHECK(vkBeginCommandBuffer(cb, &begin));
  RayScene scene = {0};
  if (trace_scene) {
    int status = build_scene(pd, dev, cb, address, has_hit, triangle, options.reflected, indices, &scene);
    if (status) {
      vkDestroyCommandPool(dev, commands, NULL);
      release_scene(dev, &scene);
      return status;
    }
  }
  // The fixed stages own the trace beyond the seed. They record either
  // two slots, one payload with the incoming ray, or a hit and a miss.
  uint32_t output[12], note[34];
  const size_t output_bytes = (miss || has_hit ? 12 : 8) * sizeof(uint32_t);
  for (size_t j = 0; j < 12; j++)
    output[j] = 0x4e880000u + (uint32_t)j;
  for (size_t j = 0; j < 34; j++)
    note[j] = 0x3c880000u + (uint32_t)j;
  note[0] = seed;
  note[1] = 0;
  if (has_hit) note[16] = 0;
  VkBuffer buffers[2];
  VkDeviceMemory memory[2];
  memory[0] = host_buffer(pd, dev, output_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, output, &buffers[0]);
  memory[1] = host_buffer(pd, dev, sizeof note, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, note, &buffers[1]);
  VkShaderStageFlags observer = miss ? VK_SHADER_STAGE_RAYGEN_BIT_KHR : secondary_stage;
  if (has_hit)
    observer |= test_closest ? candidate : VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
  VkDescriptorSetLayoutBinding bindings[] = {
      {scene_first ? 1u : 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {trace_scene ? 2u : 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, observer, NULL},
      {scene_first ? 0u : 1u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
  };
  VkDescriptorSetLayoutCreateInfo dsci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0,
                                          trace_scene ? 3u : 2u, bindings};
  VkDescriptorSetLayout dsLayout;
  CHECK(vkCreateDescriptorSetLayout(dev, &dsci, NULL, &dsLayout));
  VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
                                  {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}};
  VkDescriptorPoolCreateInfo dpci = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, trace_scene ? 2u : 1u, sizes};
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &pool));
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &dsLayout};
  VkDescriptorSet set;
  CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
  for (uint32_t i = 0; i < 2; i++) {
    VkDescriptorBufferInfo descriptor = {buffers[i], 0, i == 0 ? output_bytes : sizeof note};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                  NULL,
                                  set,
                                  bindings[i].binding,
                                  0,
                                  1,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  NULL,
                                  &descriptor,
                                  NULL};
    vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
  }
  if (trace_scene) {
    VkWriteDescriptorSetAccelerationStructureKHR acceleration = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, NULL, 1, &scene.top.handle};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                  &acceleration,
                                  set,
                                  bindings[2].binding,
                                  0,
                                  1,
                                  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                  NULL,
                                  NULL,
                                  NULL};
    vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
  }
  VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsLayout, 0, NULL};
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));
  const char *caller_entry = miss || has_hit || options.callee ? "main" : entry;
  const char *other_entry = miss || options.callee ? entry : "main";
  // SPIR-V execution models RayGenerationKHR and CallableKHR.
  VkPipelineShaderStageCreateInfo stages[4] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       load_stage(dev, caller, 0, options.callee ? 5313 : 0, caller_entry), caller_entry, NULL},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, secondary_stage,
       load_stage(dev, secondary, 1, options.callee ? 5318 : 0, other_entry), other_entry, NULL}};
  VkRayTracingShaderGroupCreateInfoKHR groups[3];
  for (uint32_t j = 0; j < 2; j++) {
    groups[j] = (VkRayTracingShaderGroupCreateInfoKHR){VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
                                                       NULL,
                                                       VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
                                                       j,
                                                       VK_SHADER_UNUSED_KHR,
                                                       VK_SHADER_UNUSED_KHR,
                                                       VK_SHADER_UNUSED_KHR,
                                                       NULL};
  }
  if (has_hit) {
    const char *candidate_entry = test_closest ? "main" : entry;
    const char *closest_entry = test_closest ? entry : "main";
    // AnyHitKHR and ClosestHitKHR. Keep the test module in its selected slot.
    stages[2] = (VkPipelineShaderStageCreateInfo){
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, candidate,
        load_stage(dev, options.candidate, 2, triangle ? 5315 : 0, candidate_entry), candidate_entry, NULL};
    stages[3] = (VkPipelineShaderStageCreateInfo){
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
        load_stage(dev, options.closest, 3, triangle ? 5316 : 0, closest_entry), closest_entry, NULL};
    groups[2] = (VkRayTracingShaderGroupCreateInfoKHR){
        VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, NULL,
        triangle ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR :
                   VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR,
        VK_SHADER_UNUSED_KHR, 3, triangle ? 2u : VK_SHADER_UNUSED_KHR, triangle ? VK_SHADER_UNUSED_KHR : 2u, NULL};
  }
  VkRayTracingPipelineCreateInfoKHR pipeline = {VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
  pipeline.stageCount = has_hit ? 4u : 2u;
  pipeline.pStages = stages;
  pipeline.groupCount = group_count;
  pipeline.pGroups = groups;
  pipeline.layout = layout;
  pipeline.maxPipelineRayRecursionDepth = 1;
  VkPipeline pipe;
  VkResult result = create(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pipeline, NULL, &pipe);
  if (result != VK_SUCCESS) {
    printf("error vkCreateRayTracingPipelinesKHR failed (%d)\n", (int)result);
    exit(2);
  }
  unsigned char *ops = calloc(group_count, bytes);
  if (!ops) {
    printf("error shader group allocation failed\n");
    exit(2);
  }
  CHECK(read_handles(dev, pipe, 0, group_count, group_count * bytes, ops));
  VkBuffer sbt;
  VkDeviceMemory sbt_mem =
      host_buffer(pd, dev, allocation,
                  VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, NULL, &sbt);
  VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, sbt};
  VkDeviceAddress base = address(dev, &ai);
  if (!base) {
    printf("error could not address the shader binding table\n");
    exit(2);
  }
  VkDeviceAddress start = align_bytes(base, alignment);
  VkDeviceSize offset = start - base;
  if (offset + table_size > allocation) {
    printf("error invalid shader binding table offset\n");
    exit(2);
  }
  void *mapped;
  CHECK(vkMapMemory(dev, sbt_mem, 0, allocation, 0, &mapped));

  memcpy((unsigned char *)mapped + offset, ops, bytes);
  unsigned char *data = (unsigned char *)mapped + offset + gap;
  memcpy(data, ops + bytes, bytes);
  if (has_hit) {
    // The ray uses a record stride of one. Map every geometry to the same hit group.
    for (uint32_t i = 0; i <= indices.geometry; i++) memcpy(data + gap + i * stride, ops + 2 * bytes, bytes);
  }
  // Keep the same shader group handle in both miss records. Only the
  // four data words immediately following each handle differ.
  if (miss) {
    uint32_t sign = seed & 0x80000000u;
    uint32_t first[] = {seed, 0xc1480000u ^ sign, 0x40d80000u ^ sign, 0x40200000u ^ sign};
    uint32_t second[] = {0xc0d00000u ^ sign, 0x41040000u ^ sign, 0xc0340000u ^ sign, 0x41580000u ^ sign};
    memcpy(data + bytes, first, sizeof first);
    memcpy(data + secondary_stride, ops + bytes, bytes);
    memcpy(data + secondary_stride + bytes, second, sizeof second);
  }
  vkUnmapMemory(dev, sbt_mem);
  free(ops);
  VkStridedDeviceAddressRegionKHR raygen = {start, stride, stride},
                                  other = {start + gap, secondary_stride, secondary_size}, empty = {0};
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout, 0, 1, &set, 0, NULL);
  VkStridedDeviceAddressRegionKHR hit = {start + 2 * gap, stride, hit_size};
  trace(cb, &raygen, trace_scene ? &other : &empty, has_hit ? &hit : &empty,
        trace_scene ? &empty : &other, extent.width, extent.height, extent.depth);
  VkMemoryBarrier host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0,
                       NULL, 0, NULL);
  CHECK(vkEndCommandBuffer(cb));
  VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
  CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
  CHECK(vkQueueWaitIdle(queue));
  write_memory(dev, memory[0], output_bytes, out_path);
  write_memory(dev, memory[1], sizeof note, witness_path);
  vkDestroyCommandPool(dev, commands, NULL);
  if (trace_scene) release_scene(dev, &scene);
  vkDestroyBuffer(dev, sbt, NULL);
  vkFreeMemory(dev, sbt_mem, NULL);
  vkDestroyPipeline(dev, pipe, NULL);
  for (uint32_t i = 0; i < pipeline.stageCount; i++)
    vkDestroyShaderModule(dev, stages[i].module, NULL);
  vkDestroyPipelineLayout(dev, layout, NULL);
  vkDestroyDescriptorPool(dev, pool, NULL);
  vkDestroyDescriptorSetLayout(dev, dsLayout, NULL);
  for (int i = 0; i < 2; i++) {
    vkDestroyBuffer(dev, buffers[i], NULL);
    vkFreeMemory(dev, memory[i], NULL);
  }
  return 0;
}

// Use a separate device configuration. This launch has neither draw nor compute stages.
static int ray_dispatch(VkPhysicalDevice pd, VkPhysicalDeviceProperties props, const VkDeviceQueueCreateInfo *qci,
                        const VkExtensionProperties *extensions, uint32_t count, int has_subset,
                        char **args, RayRoute route, RayOptions options) {
  const int memory_model = options.memory_model;
  const int miss = route == RAY_MISS;
  const char *stage = ray_kind(route);
  if (props.apiVersion < VK_API_VERSION_1_2) {
    printf("unavailable %s shaders require Vulkan 1.2\n", stage);
    return VKRUN_UNAVAILABLE;
  }
  const char *required[] = {VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                            options.query ? VK_KHR_RAY_QUERY_EXTENSION_NAME : NULL};
  // Keep the optional portability subset in addition to every requested ray extension.
  const char *names[1 + sizeof required / sizeof *required];
  uint32_t enabled = 0;
  if (has_subset) names[enabled++] = "VK_KHR_portability_subset";
  for (size_t i = 0; i < sizeof required / sizeof *required; i++) {
    if (!required[i]) continue;
    int found = 0;
    for (uint32_t j = 0; j < count; j++)
      if (!strcmp(required[i], extensions[j].extensionName)) found = 1;
    if (!found) {
      printf("unavailable %s shaders require %s\n", stage, required[i]);
      return VKRUN_UNAVAILABLE;
    }
    names[enabled++] = required[i];
  }
  VkPhysicalDeviceRayQueryFeaturesKHR query = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, options.query ? &query : NULL};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR accel = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rt};
  VkPhysicalDeviceVulkan12Features core = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &accel};
  VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &core};
  vkGetPhysicalDeviceFeatures2(pd, &features);
  if (!rt.rayTracingPipeline || !accel.accelerationStructure || !core.bufferDeviceAddress) {
    printf("unavailable %s shaders require ray tracing pipelines, acceleration structures and device addresses\n",
           stage);
    return VKRUN_UNAVAILABLE;
  }
  if (options.query && !query.rayQuery) {
    printf("unavailable %s shader requires rayQuery\n", stage);
    return VKRUN_UNAVAILABLE;
  }
  // The fixed stages count invocations with a Device scope atomic.
  if (memory_model && (!core.vulkanMemoryModel || !core.vulkanMemoryModelDeviceScope)) {
    printf("unavailable %s shaders require Device scope with the Vulkan memory model\n", stage);
    return VKRUN_UNAVAILABLE;
  }
  rt = (VkPhysicalDeviceRayTracingPipelineFeaturesKHR){
      .sType = rt.sType, .pNext = options.query ? &query : NULL, .rayTracingPipeline = VK_TRUE};
  accel = (VkPhysicalDeviceAccelerationStructureFeaturesKHR){
      .sType = accel.sType, .pNext = &rt, .accelerationStructure = VK_TRUE};
  core = (VkPhysicalDeviceVulkan12Features){.sType = core.sType,
                                            .pNext = &accel,
                                            .bufferDeviceAddress = VK_TRUE,
                                            .vulkanMemoryModel = memory_model,
                                            .vulkanMemoryModelDeviceScope = memory_model};
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR limits = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
  VkPhysicalDeviceProperties2 properties = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
  vkGetPhysicalDeviceProperties2(pd, &properties);
  if (!limits.maxRayRecursionDepth || !limits.maxRayDispatchInvocationCount || !limits.shaderGroupBaseAlignment ||
      !limits.shaderGroupHandleAlignment || !limits.shaderGroupHandleSize ||
      align_bytes(limits.shaderGroupHandleSize, limits.shaderGroupHandleAlignment) > limits.maxShaderGroupStride) {
    printf("unavailable the device cannot bind a ray shader and launch a single ray\n");
    return VKRUN_UNAVAILABLE;
  }
  if ((procedural_ray(route) || triangle_ray(route)) &&
      (limits.maxRayDispatchInvocationCount < 2 || limits.maxRayHitAttributeSize < (triangle_ray(route) ? 8u : 16u))) {
    printf("unavailable insufficient ray or hit attribute limits\n");
    return VKRUN_UNAVAILABLE;
  }
  if (miss && (limits.maxRayDispatchInvocationCount < 2 || limits.shaderGroupHandleSize % 16 ||
               limits.shaderGroupBaseAlignment % 16 ||
               align_bytes((VkDeviceSize)limits.shaderGroupHandleSize + 16, limits.shaderGroupHandleAlignment) >
                   limits.maxShaderGroupStride)) {
    printf("unavailable the device cannot bind two miss shader records\n");
    return VKRUN_UNAVAILABLE;
  }
  VkDeviceCreateInfo info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &core};
  info.queueCreateInfoCount = 1;
  info.pQueueCreateInfos = qci;
  info.enabledExtensionCount = enabled;
  info.ppEnabledExtensionNames = names;
  VkDevice dev;
  CHECK(vkCreateDevice(pd, &info, NULL, &dev));
  int result = run_ray_stages(pd, dev, qci->queueFamilyIndex, &limits, args[2], args[4], args[3], args[5], args[6],
                              (uint32_t)strtoul(args[7], NULL, 16), route, options);
  vkDestroyDevice(dev, NULL);
  return result ? result : finish(pd, props, 0);
}

int main(int argc, char **argv) {
  RayRoute ray = RAY_NONE;
  if (argc > 1 && !strcmp(argv[1], "--ray-miss")) ray = RAY_MISS;
  if (argc > 1 && !strcmp(argv[1], "--ray-payload")) ray = RAY_PAYLOAD;
  if (argc > 1 && !strcmp(argv[1], "--callable")) ray = RAY_CALLABLE;
  if (argc > 1 && !strcmp(argv[1], "--ray-report")) ray = RAY_REPORT;
  if (argc > 1 && !strcmp(argv[1], "--ray-attributes")) ray = RAY_ATTRIBUTES;
  if (argc > 1 && !strcmp(argv[1], "--ray-any")) ray = RAY_ANY;
  if (argc > 1 && !strcmp(argv[1], "--ray-closest")) ray = RAY_CLOSEST;
  RayOptions ray_options = {0};
  int next = 8;
  if (procedural_ray(ray) || triangle_ray(ray)) {
    if (argc < 10 || !*argv[8] || !*argv[9] || !strncmp(argv[8], "--", 2) || !strncmp(argv[9], "--", 2)) {
      printf("error missing %s shader\n", triangle_ray(ray) ? "triangle" : "procedural");
      return 1;
    }
    ray_options.candidate = argv[next++];
    ray_options.closest = argv[next++];
  }
  if (ray && next < argc && !strcmp(argv[next], "--vulkan-memory-model")) {
    ray_options.memory_model = 1;
    next++;
  }
  if (ray == RAY_CALLABLE && next < argc && !strcmp(argv[next], "--callee")) {
    ray_options.callee = 1;
    next++;
  }
  if (ray == RAY_PAYLOAD && next < argc && !strcmp(argv[next], "--scene-first")) {
    ray_options.scene_first = 1;
    next++;
  }
  if ((ray == RAY_PAYLOAD || procedural_ray(ray)) && next < argc && !strcmp(argv[next], "--ray-query")) {
    ray_options.query = 1;
    next++;
  }
  if (procedural_ray(ray) && next < argc && !strcmp(argv[next], "--reflect-instance")) {
    ray_options.reflected = 1;
    next++;
  }
  if (ray == RAY_ATTRIBUTES && !ray_options.reflected && next < argc && !strcmp(argv[next], "--indexed-hit")) {
    ray_options.indexed = 1;
    next++;
  }
  if (ray == RAY_ATTRIBUTES && !ray_options.reflected && !ray_options.indexed && next < argc &&
      !strcmp(argv[next], "--dispatch-grid")) {
    ray_options.grid = 1;
    next++;
  }
  if (ray && (argc != next || !*argv[2] || !*argv[3] || !*argv[4] || !*argv[5] || !*argv[6] ||
              !strcmp(argv[5], argv[6]) || strlen(argv[7]) != 8 || strspn(argv[7], "0123456789abcdefABCDEF") != 8)) {
    printf("error invalid %s arguments\n", ray_kind(ray));
    return 1;
  }
  uint32_t colors = 0;
  const int depth = argc > 1 && !strcmp(argv[1], "--draw-depth");
  DrawRoute route = DRAW_TILES;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh")) route = DRAW_MESH;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh-triangle")) route = DRAW_MESH_TRIANGLE;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh-layers")) route = DRAW_MESH_LAYERS;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh-viewports")) route = DRAW_MESH_VIEWPORTS;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh-groups")) route = DRAW_MESH_GROUPS;
  if (argc > 1 && !strcmp(argv[1], "--draw-task")) route = DRAW_TASK;
  if (argc > 1 && !strcmp(argv[1], "--draw-task-array")) route = DRAW_TASK_ARRAY;
  if (argc > 1 && !strcmp(argv[1], "--draw-task-lanes")) route = DRAW_TASK_LANES;
  if (argc > 1 && !strcmp(argv[1], "--draw-task-groups")) route = DRAW_TASK_GROUPS;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh-payload")) route = DRAW_MESH_PAYLOAD;
  if (argc > 1 && !strcmp(argv[1], "--draw-mesh-points-lines")) route = DRAW_MESH_POINTS_LINES;
  if (argc > 1 && !strcmp(argv[1], "--draw-point")) route = DRAW_POINT;
  if (argc > 1 && !strcmp(argv[1], "--draw-layers")) route = DRAW_LAYERS;
  if (argc > 1 && !strcmp(argv[1], "--draw-viewports")) route = DRAW_VIEWPORTS;
  if (argc > 1 && !strcmp(argv[1], "--draw-views")) route = DRAW_VIEWS;
  if (argc > 1 && !strcmp(argv[1], "--draw-stencil")) route = DRAW_STENCIL;
  if (argc > 1 && !strcmp(argv[1], "--capture-vertices")) route = DRAW_VERTICES;
  if (argc > 1 && !strcmp(argv[1], "--capture-instances")) route = DRAW_INSTANCES;
  if (argc > 1 && !strcmp(argv[1], "--capture-base-vertex")) route = DRAW_BASE_VERTEX;
  if (argc > 1 && !strcmp(argv[1], "--capture-base-instance")) route = DRAW_BASE_INSTANCE;
  if (argc > 1 && !strcmp(argv[1], "--capture-draw-index")) route = DRAW_INDEX;
  if (argc > 1 && !strcmp(argv[1], "--capture-point-size")) route = DRAW_SIZE;
  if (argc > 1 && !strcmp(argv[1], "--capture-clip-distance")) route = DRAW_CLIP;
  if (argc > 1 && !strcmp(argv[1], "--capture-cull-distance")) route = DRAW_CULL;
  const int needs_parameters = route == DRAW_BASE_VERTEX || route == DRAW_BASE_INSTANCE || route == DRAW_INDEX;
  const int capture = route == DRAW_VERTICES || route == DRAW_INSTANCES || needs_parameters || capture_extra(route);
  const int standard_samples = argc > 1 && !strcmp(argv[1], "--draw-standard-samples");
  const int multisample = standard_samples || (argc > 1 && !strcmp(argv[1], "--draw-samples"));
  const int helper_query = argc > 1 && !strcmp(argv[1], "--draw-helper");
  if (multisample || route != DRAW_TILES || depth || helper_query || (argc > 1 && !strcmp(argv[1], "--draw"))) colors = 1;
  if (argc > 1 && !strcmp(argv[1], "--draw-mrt")) colors = 2;
  const GeometryInput *primitive = argc > 1 ? geometry_input(argv[1]) : NULL;
  const int full_patch = argc > 1 && !strcmp(argv[1], "--control-32");
  const int control_probe = full_patch || (argc > 1 && !strcmp(argv[1], "--control-triangles"));
  const int evaluate = argc > 1 && (control_probe || !strcmp(argv[1], "--evaluate-triangles") ||
      !strcmp(argv[1], "--evaluate-quads") || !strcmp(argv[1], "--evaluate-isolines"));
  if (primitive || evaluate) colors = 1;
  const int task = route == DRAW_MESH_PAYLOAD || task_probe(route);
  const int extra = evaluate ? 3 : capture || multisample || primitive || task;
  const int draw_parameters = capture && argc >= 8 && !strcmp(argv[argc - 1], "--draw-parameters");
  if (capture_extra(route) && draw_parameters) {
    printf("error unexpected draw parameters for vertex output capture\n");
    return 1;
  }
  if (needs_parameters && !draw_parameters) {
    printf("error this vertex capture requires --draw-parameters\n");
    return 1;
  }
  if (draw_parameters) --argc;
  const int geometry_shader = !capture && !primitive && !evaluate && colors && argc >= 7 && !strcmp(argv[argc - 1], "--geometry-shader");
  if (geometry_shader) --argc;
  const int projected_shadow = argc > 1 && !strcmp(argv[1], "--draw-projected-shadow");
  const int shadow = projected_shadow || (argc > 1 && !strcmp(argv[1], "--draw-shadow"));
  const int texture = shadow || (argc > 1 && !strcmp(argv[1], "--draw-texture"));
  const int graphics = colors || texture;
  const int vulkan_memory_model = ((colors && argc == 7 + extra) || (texture && argc == 10)) &&
                                  !strcmp(argv[argc - 1], "--vulkan-memory-model");
  if (vulkan_memory_model) --argc;
  if (colors ? (argc != 6 + extra || !*argv[4] || !*argv[5] || (extra && !*argv[6]) ||
                (evaluate && (!*argv[7] || !*argv[8]))) : argc < 7) {
    printf("error usage\n");
    return 1;
  }
  const char *extra_stage = extra ? argv[argc - 1] : NULL;
  if (texture && (!vulkan_memory_model || argc != 9 || !*argv[2] || !*argv[3] || !*argv[4] || !*argv[5] ||
                  strncmp(argv[6], "0:inout:", 8) || strncmp(argv[7], "1:inout:", 8) ||
                  strncmp(argv[8], "res:", 4) || !argv[8][4] || !argv[6][8] || !argv[7][8] ||
                  strchr(argv[6] + 8, ':') || strchr(argv[7] + 8, ':') ||
                  strlen(argv[6] + 8) >= sizeof(((Buf *)0)->path) || strlen(argv[7] + 8) >= sizeof(((Buf *)0)->path) ||
                  !strcmp(argv[6] + 8, argv[7] + 8) || !strcmp(argv[5], argv[6] + 8) || !strcmp(argv[5], argv[7] + 8))) {
    printf("error invalid texture draw arguments\n");
    return 1;
  }
  PatchStages patch = {0};
  if (evaluate) patch = (PatchStages){argv[6], argv[7], control_probe, full_patch ? 32u : 3u};
  argc -= extra;
  const char *spv_path = argv[1], *entry = argv[2];
  uint32_t gx = 0, gy = 0, gz = 0;
  if (!graphics && !ray) {
    gx = (uint32_t)atoi(argv[3]);
    gy = (uint32_t)atoi(argv[4]);
    gz = (uint32_t)atoi(argv[5]);
  }
  int nb = 0;
  Buf *bufs = calloc((size_t)(argc - 6), sizeof(Buf));
  const char *push_path = NULL, *readback = NULL;
  Res *res = NULL;
  int nr = 0, use_addresses = 0, specialize = 0, storage_arrays = 0, uniform_arrays = 0;
  uint32_t word = 0;
  for (int a = 6; !ray && a < argc; a++) {
    if (!strncmp(argv[a], "spec0:", 6)) {
      const char *hex = argv[a] + 6;
      if (specialize || strlen(hex) != 8 || strspn(hex, "0123456789abcdefABCDEF") != 8) {
        printf("error invalid specialization word\n");
        return 1;
      }
      word = (uint32_t)strtoul(hex, NULL, 16);
      specialize = 1;
      continue;
    }
    if (!strncmp(argv[a], "res:", 4)) {
      if (res) {
        printf("error more than one resource manifest\n");
        return 1;
      }
      res = read_manifest(argv[a] + 4, &nr);
      continue;
    }
    if (!strncmp(argv[a], "readback:", 9)) {
      if (readback || !argv[a][9]) {
        printf("error invalid storage readback path\n");
        return 1;
      }
      readback = argv[a] + 9;
      continue;
    }
    if (!strncmp(argv[a], "push:", 5)) {
      if (push_path) {
        printf("error more than one push-constant file\n");
        return 1;
      }
      push_path = argv[a] + 5;
      continue;
    }
    char tmp[1200] = {0};
    strncpy(tmp, argv[a], sizeof tmp - 1);
    char *b = strtok(tmp, ":"), *m = strtok(NULL, ":"), *p = strtok(NULL, ":"), *s = strtok(NULL, ":");
    if (!b || !m || !p || argv[a][0] == ':' || strstr(argv[a], "::") || strlen(argv[a]) >= sizeof tmp) {
      printf("error bad buffer spec %s\n", argv[a]);
      return 1;
    }
    Buf *buf = &bufs[nb++];
    if (!buffer_binding(b, buf)) {
      printf("error bad descriptor binding in %s\n", argv[a]);
      return 1;
    }
    int uniform_addresses = !strcmp(m, "uniform-addresses");
    buf->uniform = uniform_addresses || !strcmp(m, "uniform");
    buf->addresses = uniform_addresses || !strcmp(m, "addresses");
    if (!buf->uniform && !buf->addresses && strcmp(m, "in") && strcmp(m, "out") && strcmp(m, "inout")) {
      printf("error bad buffer mode %s\n", m);
      return 1;
    }
    use_addresses |= buf->addresses;
    storage_arrays |= buf->array && !buf->uniform;
    uniform_arrays |= buf->array && buf->uniform;
    buf->mode = buf->addresses ? 0 : !strcmp(m, "in") || buf->uniform ? 1 : !strcmp(m, "out") ? 2 : 3;
    strncpy(buf->path, p, sizeof buf->path - 1);
    if (buf->array) {
      uint32_t bytes = 0;
      if (strtok(NULL, ":") || argv[a][strlen(argv[a]) - 1] == ':' ||
          (s && (!descriptor_index(s, &bytes) || !bytes)) || (buf->mode == 2 && !s)) {
        printf("error bad array buffer size\n");
        return 1;
      }
      buf->size = bytes;
    } else {
      buf->size = s ? (VkDeviceSize)atoll(s) : 0;
    }
  }

  if (texture && !sample_resources(res, nr, shadow)) {
    printf("error expected one %s\n", shadow ? "D32_SFLOAT texture and one comparison sampler"
                                            : "sampled RGBA32F texture and one sampler");
    return 1;
  }
  if (readback && (nr != 1 || res->levels != 1 || res->samples != 1 ||
                   (res->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    !(res->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && res->count == 1)))) {
    printf("error readback needs one single-sample, single-level storage image binding or one texel buffer\n");
    return 1;
  }
  if ((storage_arrays || uniform_arrays) && use_addresses) {
    printf("error buffer arrays cannot use address tables\n");
    return 1;
  }
  // Each set and binding names exactly one scalar, one array or one manifest resource.
  for (int i = 0; i < nb + nr; i++) {
    uint32_t set = i < nb ? bufs[i].set : res[i - nb].set;
    uint32_t binding = i < nb ? bufs[i].binding : res[i - nb].binding;
    if (i < nb && bufs[i].array) {
      if (bufs[i].element) {
        if (!i || !bufs[i - 1].array || bufs[i - 1].set != set || bufs[i - 1].binding != binding ||
            bufs[i - 1].element + 1 != bufs[i].element) {
          printf("error buffer array %u.%u must start at [0] and use consecutive elements\n", set, binding);
          return 1;
        }
        if (bufs[i - 1].uniform != bufs[i].uniform) {
          printf("error buffer array %u.%u mixes uniform and storage buffers\n", set, binding);
          return 1;
        }
        continue;
      }
    }
    for (int j = 0; j < i; j++) {
      if (set == (j < nb ? bufs[j].set : res[j - nb].set) &&
          binding == (j < nb ? bufs[j].binding : res[j - nb].binding)) {
        printf("error duplicate descriptor binding %u.%u\n", set, binding);
        return 1;
      }
    }
  }

  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vkrun", 1, "none", 1, VK_API_VERSION_1_3};
  // Portability enumeration is required for MoltenVK and absent on native drivers (e.g. Mesa lavapipe).
  uint32_t n_iext = 0;
  vkEnumerateInstanceExtensionProperties(NULL, &n_iext, NULL);
  VkExtensionProperties *iprops = calloc(n_iext ? n_iext : 1, sizeof *iprops);
  vkEnumerateInstanceExtensionProperties(NULL, &n_iext, iprops);
  int has_portability = 0;
  for (uint32_t i = 0; i < n_iext; i++)
    if (!strcmp(iprops[i].extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) has_portability = 1;
  const char *iexts[] = {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
                         VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME};
  VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.flags = has_portability ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0;
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = has_portability ? 2 : 0;
  ici.ppEnabledExtensionNames = iexts;
  VkInstance inst;
  CHECK(vkCreateInstance(&ici, NULL, &inst));
  uint32_t npd = 1;
  VkPhysicalDevice pd;
  VkResult devices = vkEnumeratePhysicalDevices(inst, &npd, &pd);
  if (devices != VK_SUCCESS && devices != VK_INCOMPLETE) {
    printf("error vkEnumeratePhysicalDevices failed (%d)\n", (int)devices);
    return 2;
  }
  if (npd == 0) {
    printf("unavailable no device\n");
    return VKRUN_UNAVAILABLE;
  }
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(pd, &props);
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
  VkQueueFamilyProperties qf[16];
  if (nq > 16) nq = 16;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
  uint32_t qfi = 0;
  for (uint32_t i = 0; i < nq; i++)
    if (qf[i].queueFlags & (graphics ? VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT)) {
      qfi = i;
      break;
    }
  if (ray && (!nq || !(qf[qfi].queueFlags & VK_QUEUE_COMPUTE_BIT))) {
    printf("unavailable no compute queue for %s shaders\n", ray_kind(ray));
    return VKRUN_UNAVAILABLE;
  }
  if (graphics && (!nq || !(qf[qfi].queueFlags & VK_QUEUE_GRAPHICS_BIT))) {
    printf("unavailable no graphics queue\n");
    return VKRUN_UNAVAILABLE;
  }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfi, 1, &prio};
  uint32_t n_dext = 0;
  vkEnumerateDeviceExtensionProperties(pd, NULL, &n_dext, NULL);
  VkExtensionProperties *dprops = calloc(n_dext ? n_dext : 1, sizeof *dprops);
  vkEnumerateDeviceExtensionProperties(pd, NULL, &n_dext, dprops);
  int transform_feedback = 0;
  int has_subset = 0, stencil_export = 0, mesh_shader = 0, atomic_float = 0, atomic_float2 = 0;
  int derivatives = 0, subgroup_vote = 0;
  for (uint32_t i = 0; i < n_dext; i++) {
    if (!strcmp(dprops[i].extensionName, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME)) transform_feedback = 1;
    if (!strcmp(dprops[i].extensionName, "VK_KHR_compute_shader_derivatives")) derivatives = 1;
    if (!strcmp(dprops[i].extensionName, VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME)) subgroup_vote = 1;
    if (!strcmp(dprops[i].extensionName, "VK_KHR_portability_subset")) has_subset = 1;
    if (!strcmp(dprops[i].extensionName, "VK_EXT_shader_stencil_export")) stencil_export = 1;
    if (!strcmp(dprops[i].extensionName, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) atomic_float = 1;
    if (!strcmp(dprops[i].extensionName, VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME)) atomic_float2 = 1;
#ifdef VK_EXT_mesh_shader
    if (!strcmp(dprops[i].extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME)) mesh_shader = 1;
#endif
  }
  // Compute can use portability, both atomic extensions, derivatives and subgroup votes.
  const char *dexts[5];
  uint32_t enabled = 0;
  if (has_subset) dexts[enabled++] = "VK_KHR_portability_subset";
  if (ray) {
    int status = ray_dispatch(pd, props, &qci, dprops, n_dext, has_subset, argv, ray, ray_options);
    vkDestroyInstance(inst, NULL);
    free(iprops);
    free(dprops);
    free(bufs);
    return status;
  }
  if (route == DRAW_STENCIL) {
    if (!stencil_export) {
      printf("unavailable the device has no shader stencil export\n");
      return VKRUN_UNAVAILABLE;
    }
    dexts[enabled++] = "VK_EXT_shader_stencil_export";
  }
  if (mesh_draw(route)) {
    // The stage-link tests compile for Vulkan 1.3. The coverage draws use 1.2.
    if (route == DRAW_MESH && props.apiVersion < VK_API_VERSION_1_3) {
      printf("unavailable the mesh stage pair requires Vulkan 1.3\n");
      return VKRUN_UNAVAILABLE;
    }
    if (!mesh_shader || props.apiVersion < VK_API_VERSION_1_2) {
      printf("unavailable mesh draws require Vulkan 1.2 and VK_EXT_mesh_shader\n");
      return VKRUN_UNAVAILABLE;
    }
    dexts[enabled++] = "VK_EXT_mesh_shader";
  }
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  if (props.apiVersion >= VK_API_VERSION_1_2) {
    features.pNext = &f11;
    f11.pNext = &f12;
    if (props.apiVersion >= VK_API_VERSION_1_3) f12.pNext = &f13;
  }
#ifdef VK_EXT_mesh_shader
  VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  if (mesh_draw(route)) {
    mesh.pNext = features.pNext;
    features.pNext = &mesh;
  }
#endif
  VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
  if (primitive && (primitive->feedback || primitive->streams)) {
    if (!transform_feedback || props.apiVersion < VK_API_VERSION_1_1) {
      printf("unavailable the device does not expose VK_EXT_transform_feedback\n");
      return VKRUN_UNAVAILABLE;
    }
    dexts[enabled++] = VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME;
    feedback.pNext = features.pNext;
    features.pNext = &feedback;
  }
  // DXC also declares this extension for compute quad reads. Use the NV
  // spelling of the shared feature structure for headers predating KHR promotion.
  VkPhysicalDeviceComputeShaderDerivativesFeaturesNV derivative_modes = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV};
  if (!graphics && derivatives && props.apiVersion >= VK_API_VERSION_1_1) {
    dexts[enabled++] = "VK_KHR_compute_shader_derivatives";
    derivative_modes.pNext = features.pNext;
    features.pNext = &derivative_modes;
  }
  // A driver can execute a floating-point atomic even when the device was
  // created without permission to use it. Query and enable only the features
  // it advertises. Min/max needs the second extension as well as the first.
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT af2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT};
  if (atomic_float && props.apiVersion >= VK_API_VERSION_1_1) {
    dexts[enabled++] = VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME;
    af.pNext = features.pNext;
    features.pNext = &af;
    if (atomic_float2) {
      dexts[enabled++] = VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME;
      af2.pNext = features.pNext;
      features.pNext = &af2;
    }
  }
  if (props.apiVersion >= VK_API_VERSION_1_1) vkGetPhysicalDeviceFeatures2(pd, &features);
  if (primitive && primitive->streams) {
    VkPhysicalDeviceTransformFeedbackPropertiesEXT limits = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 properties = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
    vkGetPhysicalDeviceProperties2(pd, &properties);
    if (!feedback.geometryStreams || limits.maxTransformFeedbackStreams < primitive->streams ||
        limits.maxTransformFeedbackBuffers < primitive->streams ||
        limits.maxTransformFeedbackBufferSize < 256u / primitive->streams ||
        limits.maxTransformFeedbackBufferDataStride < 16 || limits.maxTransformFeedbackBufferDataSize < 16 ||
        limits.maxTransformFeedbackStreamDataSize < 16) {
      if (primitive->streams == 2) {
        printf("unavailable expected two Vulkan geometry streams and two feedback bindings\n");
      } else {
        printf("unavailable expected explicit stream zero and a Vulkan feedback binding\n");
      }
      return VKRUN_UNAVAILABLE;
    }
  }
  if (primitive && primitive->feedback && !feedback.transformFeedback) {
    printf("unavailable the device has no transform feedback feature\n");
    return VKRUN_UNAVAILABLE;
  }
#ifdef VK_EXT_mesh_shader
  if (mesh_draw(route)) {
    if (!mesh.meshShader) {
      printf("unavailable the device has no mesh shader support\n");
      return VKRUN_UNAVAILABLE;
    }
    if (group_draw(route) || task) {
      VkPhysicalDeviceMeshShaderPropertiesEXT limits = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
      VkPhysicalDeviceProperties2 properties = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
      vkGetPhysicalDeviceProperties2(pd, &properties);
      uint32_t task_groups = group_draw(route) ? 2 : 1;
      uint32_t lanes = route == DRAW_TASK_LANES ? 2 : 1;
      size_t payload_bytes = sizeof(uint32_t) * (route == DRAW_TASK_ARRAY || route == DRAW_TASK_LANES ? 2 : 1);
      if (task && (!mesh.taskShader || limits.maxTaskWorkGroupCount[0] < task_groups ||
                   limits.maxTaskWorkGroupTotalCount < task_groups ||
                   limits.maxTaskWorkGroupSize[0] < lanes || limits.maxTaskWorkGroupInvocations < lanes ||
                   limits.maxTaskPayloadSize < payload_bytes ||
                   limits.maxTaskPayloadAndSharedMemorySize < payload_bytes ||
                   limits.maxMeshPayloadAndSharedMemorySize < payload_bytes)) {
        printf("unavailable the device cannot dispatch the requested task groups with this payload\n");
        return VKRUN_UNAVAILABLE;
      }
      uint32_t groups = task ? 1 : 2;
      if (limits.maxMeshWorkGroupCount[0] < groups || limits.maxMeshWorkGroupTotalCount < groups) {
        printf("unavailable the device cannot dispatch the requested mesh workgroups\n");
        return VKRUN_UNAVAILABLE;
      }
    }
    mesh = (VkPhysicalDeviceMeshShaderFeaturesEXT){
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        .pNext = mesh.pNext,
        .meshShader = VK_TRUE,
        .taskShader = task,
    };
  }
#endif
  features.features.robustBufferAccess = VK_FALSE;
  f13.robustImageAccess = VK_FALSE;
  if (texture && !features.features.fragmentStoresAndAtomics) {
    printf("unavailable the device cannot write a fragment storage buffer\n");
    return VKRUN_UNAVAILABLE;
  }
  if (helper_query && (props.apiVersion < VK_API_VERSION_1_3 || !f13.shaderDemoteToHelperInvocation)) {
    printf("unavailable the device cannot query fragment helper invocations through Vulkan 1.3\n");
    return VKRUN_UNAVAILABLE;
  }
  if (standard_samples && !props.limits.standardSampleLocations) {
    printf("unavailable the device lacks standard sample locations\n");
    return VKRUN_UNAVAILABLE;
  }
  if (multisample && (!features.features.sampleRateShading ||
                      !(props.limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_4_BIT) ||
                      props.limits.maxColorAttachments < 4 || props.limits.maxFragmentOutputAttachments < 4 ||
                      !props.limits.maxPerStageDescriptorInputAttachments)) {
    printf("unavailable the device cannot read four individual color samples\n");
    return VKRUN_UNAVAILABLE;
  }
  if (route == DRAW_VIEWS) {
    // This runner enables Vulkan 1.1 feature bits through the Vulkan 1.2 feature chain.
    if (!f11.multiview) {
      printf("unavailable the device does not enable multiview\n");
      return VKRUN_UNAVAILABLE;
    }
    VkPhysicalDeviceMultiviewProperties views = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES};
    VkPhysicalDeviceProperties2 properties = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &views};
    vkGetPhysicalDeviceProperties2(pd, &properties);
    if (views.maxMultiviewViewCount < 3 || props.limits.maxImageArrayLayers < 3) {
      printf("unavailable the device cannot draw three views\n");
      return VKRUN_UNAVAILABLE;
    }
  }
  // The vertex fixture and mesh outputs route primitives directly. Below Vulkan 1.2 the runner does not request
  // VK_EXT_shader_viewport_index_layer, so both of these output features are unavailable.
  if ((route == DRAW_LAYERS || route == DRAW_MESH_LAYERS) &&
      (!f12.shaderOutputLayer || props.limits.maxFramebufferLayers < 2 || props.limits.maxImageArrayLayers < 2)) {
    printf("unavailable the device cannot route primitives to two framebuffer layers\n");
    return VKRUN_UNAVAILABLE;
  }
  if ((route == DRAW_VIEWPORTS || route == DRAW_MESH_VIEWPORTS) &&
      (!f12.shaderOutputViewportIndex || !features.features.multiViewport || props.limits.maxViewports < 2)) {
    printf("unavailable the device cannot route primitives to two viewports\n");
    return VKRUN_UNAVAILABLE;
  }
  if (route == DRAW_POINT) {
    // PointCoord depends on the actual rasterized size. Reject devices that would clamp or round it.
    const double step = props.limits.pointSizeGranularity;
    const double steps = step > 0 ? (4.0 - props.limits.pointSizeRange[0]) / step : -1;
    if (!features.features.largePoints || props.limits.pointSizeRange[1] < 4.0 ||
        !(steps >= 0 && steps <= UINT32_MAX && steps == (uint32_t)steps)) {
      printf("unavailable the device cannot rasterize a four-pixel point\n");
      return VKRUN_UNAVAILABLE;
    }
  }
  // PrimitiveId and some Layer inputs require Geometry even without a geometry stage.
  // The point-emitting probes omit PointSize. Use Vulkan's fixed one-pixel
  // size instead of enabling a feature that requires each vertex to write it.
  if (primitive || evaluate) features.features.shaderTessellationAndGeometryPointSize = VK_FALSE;
  if (evaluate && !features.features.tessellationShader) {
    printf("unavailable the device has no tessellation shader support\n");
    return VKRUN_UNAVAILABLE;
  }
  if (evaluate && patch.input_points > props.limits.maxTessellationPatchSize) {
    printf("unavailable the requested input patch exceeds maxTessellationPatchSize\n");
    return VKRUN_UNAVAILABLE;
  }
  if ((geometry_shader || capture || primitive || evaluate) && !features.features.geometryShader) {
    printf("unavailable the device has no geometry shader support\n");
    return VKRUN_UNAVAILABLE;
  }
  if (capture) {
    if ((route == DRAW_CLIP && !features.features.shaderClipDistance) ||
        (route == DRAW_CULL && !features.features.shaderCullDistance)) {
      printf("unavailable the device cannot pass the requested clip or cull distance\n");
      return VKRUN_UNAVAILABLE;
    }
    if (route == DRAW_SIZE && (!features.features.shaderTessellationAndGeometryPointSize ||
                               !features.features.largePoints || props.limits.pointSizeRange[1] < 2.0f)) {
      printf("unavailable the device cannot pass the point size to geometry\n");
      return VKRUN_UNAVAILABLE;
    }
    if (route == DRAW_INDEX && (!features.features.multiDrawIndirect || props.limits.maxDrawIndirectCount < 4)) {
      printf("unavailable the device cannot execute four indirect draws\n");
      return VKRUN_UNAVAILABLE;
    }
    if (draw_parameters && !f11.shaderDrawParameters) {
      printf("unavailable the device lacks shader draw parameters\n");
      return VKRUN_UNAVAILABLE;
    }
    VkFormatProperties format;
    vkGetPhysicalDeviceFormatProperties(pd, VK_FORMAT_R32G32B32A32_SFLOAT, &format);
    if (!(format.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
      printf("unavailable the device lacks RGBA32F vertex attributes\n");
      return VKRUN_UNAVAILABLE;
    }
  }
  // Below API 1.2 the runner does not request VK_KHR_vulkan_memory_model.
  if (vulkan_memory_model && !f12.vulkanMemoryModel) {
    printf("unavailable the device has no Vulkan memory model\n");
    return VKRUN_UNAVAILABLE;
  }
  if (use_addresses && !f12.bufferDeviceAddress) {
    printf("unavailable the device has no buffer device addresses\n");
    return VKRUN_UNAVAILABLE;
  }
  // Storage fixtures index runtime-sized tables. Fixed uniform arrays with literal indices need neither feature.
  if (storage_arrays && (!f12.runtimeDescriptorArray || !f12.shaderStorageBufferArrayNonUniformIndexing ||
                         !features.features.shaderStorageBufferArrayDynamicIndexing)) {
    printf("unavailable the device lacks storage-buffer array indexing\n");
    return VKRUN_UNAVAILABLE;
  }
  if (!features.features.shaderStorageImageMultisample) {
    for (int i = 0; i < nr; i++) {
      if (res[i].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && res[i].samples > 1) {
        printf("unavailable the device has no multisampled storage images\n");
        return VKRUN_UNAVAILABLE;
      }
    }
  }
  size_t spv_n = 0;
  uint32_t *spv = NULL;
  if (!graphics) {
    spv = read_file(spv_path, &spv_n);
    if (!spv) {
      printf("error cannot read %s\n", spv_path);
      return 1;
    }
    if (needs_subgroup_vote(spv, spv_n)) {
      if (!subgroup_vote) {
        free(spv);
        printf("unavailable the device does not expose VK_EXT_shader_subgroup_vote\n");
        return VKRUN_UNAVAILABLE;
      }
      dexts[enabled++] = VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME;
    }
  }
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = props.apiVersion >= VK_API_VERSION_1_1 ? &features : NULL;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = enabled;
  dci.ppEnabledExtensionNames = dexts;
  VkDevice dev;
  CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
  VkQueue q;
  vkGetDeviceQueue(dev, qfi, 0, &q);

  if (colors) {
    draw(pd, dev, q, qfi, argv[2], argv[3], argv[4], argv[5], colors, depth, route,
         multisample ? extra_stage : NULL, (capture || primitive || evaluate) ? extra_stage : NULL, primitive, patch,
         task ? extra_stage : NULL, NULL);
    return finish(pd, props, 0);
  }
  VkShaderModule sm = VK_NULL_HANDLE;
  if (spv) {
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spv_n, spv};
    CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(spv);
  }

  size_t push_n = 0;
  void *push = NULL;
  if (push_path) {
    push = read_file(push_path, &push_n);
    if (!push) {
      printf("error cannot read %s\n", push_path);
      return 1;
    }
    if (push_n > props.limits.maxPushConstantsSize) push_n = props.limits.maxPushConstantsSize;
    push_n &= ~(size_t)3;
    if (!push_n) {
      printf("error empty push-constant file %s\n", push_path);
      return 1;
    }
  }
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)push_n};

  uint32_t n_sets = 1;
  for (int i = 0; i < nb; i++)
    if (bufs[i].set + 1 > n_sets) n_sets = bufs[i].set + 1;
  for (int i = 0; i < nr; i++)
    if (res[i].set + 1 > n_sets) n_sets = res[i].set + 1;
  if (n_sets > props.limits.maxBoundDescriptorSets) {
    printf("error %u descriptor sets exceed the device's %u\n", n_sets, props.limits.maxBoundDescriptorSets);
    return 2;
  }
  // Binding i < nb is buffer i, binding nb + j resource j; each set's layout lists its own.
  VkDescriptorSetLayoutBinding *lb = calloc((size_t)(nb + nr + 1), sizeof *lb);
  uint32_t pool[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER + 1] = {0};
  VkShaderStageFlags stage = texture ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_COMPUTE_BIT;
  for (int i = 0; i < nb; i++) {
    lb[i].binding = bufs[i].binding;
    lb[i].descriptorType = bufs[i].uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    // A table has one layout entry but still consumes and writes one descriptor per element.
    lb[i - bufs[i].element].descriptorCount++;
    lb[i].stageFlags = stage;
    pool[lb[i].descriptorType] += 1;
  }
  uint32_t storage_count = pool[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER];
  uint32_t uniform_count = pool[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER];
  if (uniform_arrays && (uniform_count > props.limits.maxPerStageDescriptorUniformBuffers ||
                         uniform_count > props.limits.maxDescriptorSetUniformBuffers)) {
    printf("unavailable too many uniform-buffer descriptors\n");
    return VKRUN_UNAVAILABLE;
  }
  if (storage_arrays && (storage_count > props.limits.maxPerStageDescriptorStorageBuffers ||
                         storage_count > props.limits.maxDescriptorSetStorageBuffers)) {
    printf("unavailable too many storage-buffer descriptors\n");
    return VKRUN_UNAVAILABLE;
  }
  for (int j = 0; j < nr; j++) {
    VkDescriptorSetLayoutBinding *l = &lb[nb + j];
    l->binding = res[j].binding;
    l->descriptorType = (VkDescriptorType)res[j].type;
    l->descriptorCount = res[j].count;
    l->stageFlags = stage;
    pool[res[j].type] += res[j].count;
  }
  VkDescriptorSetLayout *dsl = calloc(n_sets, sizeof *dsl);
  VkDescriptorSetLayoutBinding *in_set = calloc((size_t)(nb + nr + 1), sizeof *in_set);
  for (uint32_t set = 0; set < n_sets; set++) {
    uint32_t count = 0;
    for (int i = 0; i < nb + nr; i++)
      if (lb[i].descriptorCount && (i < nb ? bufs[i].set : res[i - nb].set) == set) in_set[count++] = lb[i];
    VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, count, in_set};
    CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl[set]));
  }
  VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, n_sets, dsl,
                                     push ? 1u : 0u, &pcr};
  VkPipelineLayout pl;
  CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
  VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = sm;
  cpci.stage.pName = entry;
  VkSpecializationMapEntry map = {0, 0, sizeof word};
  VkSpecializationInfo info = {1, &map, sizeof word, &word};
  if (specialize)
    cpci.stage.pSpecializationInfo = &info;
  cpci.layout = pl;
  VkPipeline pipe = VK_NULL_HANDLE;
  if (!texture) CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

  for (int i = 0; i < nb; i++) {
    size_t n = 0;
    void *data = NULL;
    if (bufs[i].mode & 1) {
      data = read_file(bufs[i].path, &n);
      if (!data) {
        printf("error cannot read %s\n", bufs[i].path);
        return 1;
      }
      if (texture) {
        const int projected_input = projected_shadow && bufs[i].binding == 0;
        const size_t words = projected_input ? 5 : 4;
        if (n != (words + 32) * sizeof(float)) {
          printf("error expected %s data words and 32 guard words\n", projected_input ? "five" : "four");
          return 1;
        }
        if (projected_input) {
          float divisor;
          memcpy(&divisor, (const unsigned char *)data + 3 * sizeof(float), sizeof divisor);
          if (divisor != 1.0f && divisor != 2.0f) {
            printf("error expected a projection divisor of one or two\n");
            return 1;
          }
        }
      }
      if (!bufs[i].size) bufs[i].size = n;
    }
    if (bufs[i].addresses) bufs[i].size = 8 * (VkDeviceSize)nb;
    if (bufs[i].array && bufs[i].size > props.limits.maxStorageBufferRange) {
      printf("unavailable storage-buffer array element exceeds device limit\n");
      return VKRUN_UNAVAILABLE;
    }
    if (!bufs[i].size) {
      printf("error buffer %u.%u has no size\n", bufs[i].set, bufs[i].binding);
      return 1;
    }
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bufs[i].size,
                              bufs[i].uniform ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    if (use_addresses) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    CHECK(vkCreateBuffer(dev, &bci, NULL, &bufs[i].buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, bufs[i].buf, &mr);
    VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL,
                                       VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, use_addresses ? &flags : NULL, mr.size,
                                find_mem(pd, mr.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    CHECK(vkAllocateMemory(dev, &mai, NULL, &bufs[i].mem));
    CHECK(vkBindBufferMemory(dev, bufs[i].buf, bufs[i].mem, 0));
    void *mapped;
    CHECK(vkMapMemory(dev, bufs[i].mem, 0, bufs[i].size, 0, &mapped));
    memset(mapped, 0, (size_t)bufs[i].size);
    if (data) memcpy(mapped, data, n < bufs[i].size ? n : (size_t)bufs[i].size);
    vkUnmapMemory(dev, bufs[i].mem);
    free(data);
  }
  for (int i = 0; i < nb; i++) {
    if (!bufs[i].addresses) continue;
    uint64_t *mapped;
    CHECK(vkMapMemory(dev, bufs[i].mem, 0, bufs[i].size, 0, (void **)&mapped));
    for (int j = 0; j < nb; j++) {
      VkBufferDeviceAddressInfo info = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, bufs[j].buf};
      mapped[j] = vkGetBufferDeviceAddress(dev, &info);
    }
    vkUnmapMemory(dev, bufs[i].mem);
  }

  VkSampler samplers[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // the second one compares
  for (int j = 0; j < nr; j++) {
    create_resource(pd, dev, &res[j], readback != NULL, texture);
    VkSampler *sampler = &samplers[res[j].compares != 0];
    if (*sampler == VK_NULL_HANDLE && (res[j].type == VK_DESCRIPTOR_TYPE_SAMPLER ||
                                       res[j].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
      VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
      sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
      sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
      sci.maxLod = VK_LOD_CLAMP_NONE;
      sci.compareEnable = res[j].compares != 0;
      sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
      CHECK(vkCreateSampler(dev, &sci, NULL, sampler));
    }
  }

  // Pool sizes must be positive, so a type nothing uses is left out.
  VkDescriptorPoolSize ps[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER + 1];
  uint32_t n_ps = 0;
  for (uint32_t type = 0; type <= VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; type++)
    if (pool[type]) ps[n_ps++] = (VkDescriptorPoolSize){(VkDescriptorType)type, pool[type]};
  if (!n_ps) ps[n_ps++] = (VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
  VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, n_sets, n_ps, ps};
  VkDescriptorPool dp;
  CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, n_sets, dsl};
  VkDescriptorSet *ds = calloc(n_sets, sizeof *ds);
  CHECK(vkAllocateDescriptorSets(dev, &dsai, ds));
  VkDescriptorBufferInfo *dbi = calloc((size_t)(nb ? nb : 1), sizeof *dbi);
  VkWriteDescriptorSet *w = calloc((size_t)(nb + nr + 1), sizeof *w);
  for (int i = 0; i < nb; i++) {
    dbi[i].buffer = bufs[i].buf;
    dbi[i].range = VK_WHOLE_SIZE;
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = ds[bufs[i].set];
    w[i].dstBinding = bufs[i].binding;
    w[i].dstArrayElement = bufs[i].element;
    w[i].descriptorCount = 1;
    w[i].descriptorType = lb[i].descriptorType;
    w[i].pBufferInfo = &dbi[i];
  }
  for (int j = 0; j < nr; j++) {
    VkWriteDescriptorSet *x = &w[nb + j];
    x->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    x->dstSet = ds[res[j].set];
    x->dstBinding = res[j].binding;
    x->descriptorCount = res[j].count;
    x->descriptorType = (VkDescriptorType)res[j].type;
    if (is_texel_buffer(res[j].type)) {
      x->pTexelBufferView = res[j].buffer_views;
      continue;
    }
    VkDescriptorImageInfo *info = calloc(res[j].count, sizeof *info);
    for (uint32_t e = 0; e < res[j].count; e++) {
      if (res[j].type == VK_DESCRIPTOR_TYPE_SAMPLER || res[j].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        info[e].sampler = samplers[res[j].compares != 0];
      if (is_image(res[j].type)) {
        info[e].imageView = res[j].views[e];
        info[e].imageLayout = final_layout(&res[j]);
      }
    }
    x->pImageInfo = info;
  }
  vkUpdateDescriptorSets(dev, (uint32_t)(nb + nr), w, 0, NULL);
  if (texture) {
    TextureProbe probe = {pl, ds[0], res, nr};
    draw(pd, dev, q, qfi, argv[2], argv[3], argv[4], argv[5], 1, 0, DRAW_TILES,
         NULL, NULL, NULL, patch, NULL, &probe);
    for (int i = 0; i < nb; ++i)
      write_memory(dev, bufs[i].mem, bufs[i].size, bufs[i].path);
    return finish(pd, props, 0);
  }

  VkQueryPoolCreateInfo qpci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
  VkQueryPool qp;
  CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qp));
  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfi};
  VkCommandPool cp;
  CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
  VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cp,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
  VkCommandBufferBeginInfo cbbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
  CHECK(vkBeginCommandBuffer(cb, &cbbi));
  for (int j = 0; j < nr; j++) upload_resource(cb, &res[j], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  vkCmdResetQueryPool(cb, qp, 0, 2);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, n_sets, ds, 0, NULL);
  if (push) vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)push_n, push);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
  vkCmdDispatch(cb, gx, gy, gz);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
  if (readback) download_resource(cb, res);
  CHECK(vkEndCommandBuffer(cb));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
  CHECK(vkQueueWaitIdle(q));
  uint64_t ts[2] = {0, 0};
  double gpu_ns = 0;
  if (vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
    gpu_ns = (double)(ts[1] - ts[0]) * props.limits.timestampPeriod;

  for (int i = 0; i < nb; i++) {
    if (!(bufs[i].mode & 2)) continue;
    write_memory(dev, bufs[i].mem, bufs[i].size, bufs[i].path);
  }
  if (readback) write_memory(dev, res->readback_memory, res->count * res->element, readback);
  return finish(pd, props, gpu_ns);
}
