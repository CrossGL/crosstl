// vkrun: execute one SPIR-V dispatch or draw on the first Vulkan device the loader exposes.
// usage: vkrun <--draw|--draw-mrt> <vertex.spv> <fragment.spv> <fragment-entry> <output> [--vulkan-memory-model] [--geometry-shader]
//   The draw fixture issues twelve vertices, with vertex entry main and no descriptors.
//   The output contains one or two tightly packed 4x4 RGBA32F color images in location order.
//
// usage: vkrun <module.spv> <entry> <gx> <gy> <gz> [<set>.]<binding>:<in|out|inout|uniform|addresses|uniform-addresses>:<file>[:<bytes>] ...
//              [push:<file>] [res:<manifest>] [readback:<file>] [spec0:<word>]
//   A buffer lives in descriptor set 0 unless its binding names another set. `in`/`out`/`inout` buffers are
//   storage buffers: for `in`/`inout` the file is uploaded, for `out`/`inout` the buffer is written back to the
//   same path (an `out` buffer needs :<bytes>). A `uniform` buffer is a uniform buffer uploaded from the file.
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
  uint32_t set, binding;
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

// Create the images and texel buffers of `r`, with the staging buffer its images are copied from.
static void create_resource(VkPhysicalDevice pd, VkDevice dev, Res *r, int readback) {
  if (r->type == VK_DESCRIPTOR_TYPE_SAMPLER) return;
  size_t n = 0;
  unsigned char *data = r->path[0] ? read_file(r->path, &n) : NULL;
  if (r->samples > 1 ? data != NULL : !data || !n || n % r->count) {
    printf("error cannot read %u texel sets from %s\n", r->count, r->path);
    exit(1);
  }
  r->element = (VkDeviceSize)(n / r->count);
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
static void upload_resource(VkCommandBuffer cb, const Res *r) {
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
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1,
                         &b);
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

static VkPipeline graphics_pipeline(VkDevice dev, const char *vertex_path, const char *fragment, const char *entry,
                                    VkRenderPass render, VkRect2D area, uint32_t count) {
  VkPipelineShaderStageCreateInfo stages[2] = {0};
  for (uint32_t i = 0; i < 2; ++i) {
    VkShaderModuleCreateInfo module = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module.pCode = read_file(i ? fragment : vertex_path, &module.codeSize);
    if (!module.pCode || !module.codeSize || module.codeSize % 4) {
      printf("error invalid SPIR-V stage %u\n", i);
      exit(1);
    }
    stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
    stages[i].pName = i ? entry : "main";
    CHECK(vkCreateShaderModule(dev, &module, NULL, &stages[i].module));
    free((void *)module.pCode);
  }
  VkViewport viewport = {0, 0, (float)area.extent.width, (float)area.extent.height, 0, 1};
  VkPipelineViewportStateCreateInfo viewports = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1,
                                                 &viewport, 1, &area};
  VkPipelineVertexInputStateCreateInfo vertex = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
  raster.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo samples = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState blend[2] = {0};
  for (uint32_t i = 0; i < count; ++i)
    blend[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                             VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo colors = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  colors.attachmentCount = count;
  colors.pAttachments = blend;
  VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  VkGraphicsPipelineCreateInfo pipeline = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  CHECK(vkCreatePipelineLayout(dev, &layout, NULL, &pipeline.layout));
  pipeline.renderPass = render;
  pipeline.stageCount = 2;
  pipeline.pStages = stages;
  pipeline.pVertexInputState = &vertex;
  pipeline.pInputAssemblyState = &assembly;
  pipeline.pViewportState = &viewports;
  pipeline.pRasterizationState = &raster;
  pipeline.pMultisampleState = &samples;
  pipeline.pColorBlendState = &colors;
  VkPipeline pipe;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipeline, NULL, &pipe));
  return pipe;
}

// One small draw with no descriptors, no depth test and one or two exact RGBA32F targets.
static void draw(VkPhysicalDevice pd, VkDevice dev, VkQueue queue, uint32_t qfi, const char *vertex_path,
                 const char *fragment, const char *entry, const char *output, uint32_t count) {
  const VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
  const VkExtent3D extent = {4, 4, 1};
  const VkDeviceSize bytes = 4 * sizeof(float) * extent.width * extent.height;
  VkFormatProperties formats;
  vkGetPhysicalDeviceFormatProperties(pd, format, &formats);
  VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
  if ((formats.optimalTilingFeatures & needed) != needed) {
    printf("unavailable RGBA32F color attachment readback\n");
    exit(VKRUN_UNAVAILABLE);
  }
  VkImageFormatProperties supported;
  VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  if (vkGetPhysicalDeviceImageFormatProperties(pd, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0,
                                                &supported) != VK_SUCCESS ||
      !(supported.sampleCounts & VK_SAMPLE_COUNT_1_BIT)) {
    printf("unavailable single-sample RGBA32F rendering\n");
    exit(VKRUN_UNAVAILABLE);
  }
  VkImage images[2];
  VkDeviceMemory memory[2];
  VkImageView views[2];
  VkAttachmentDescription attachments[2] = {0};
  VkAttachmentReference refs[2];
  VkClearValue clear[2];
  for (uint32_t i = 0; i < count; ++i) {
    VkImageCreateInfo image = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = format;
    image.extent = extent;
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.usage = usage;
    CHECK(vkCreateImage(dev, &image, NULL, &images[i]));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, images[i], &req);
    VkMemoryAllocateInfo alloc = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
                                   find_mem(pd, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    CHECK(vkAllocateMemory(dev, &alloc, NULL, &memory[i]));
    CHECK(vkBindImageMemory(dev, images[i], memory[i], 0));
    VkImageViewCreateInfo view = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = images[i];
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    CHECK(vkCreateImageView(dev, &view, NULL, &views[i]));
    attachments[i].format = format;
    attachments[i].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    refs[i] = (VkAttachmentReference){i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    for (int c = 0; c < 4; ++c) clear[i].color.float32[c] = -11.0f - 10.0f * i - c;
  }
  VkSubpassDescription subpass = {0};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = count;
  subpass.pColorAttachments = refs;
  // Make the final color writes and layout transition visible to the image copies.
  VkSubpassDependency barrier = {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                 VK_ACCESS_TRANSFER_READ_BIT, 0};
  VkRenderPassCreateInfo pass = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, NULL, 0, count, attachments, 1,
                                 &subpass, 1, &barrier};
  VkRenderPass render;
  CHECK(vkCreateRenderPass(dev, &pass, NULL, &render));
  VkFramebufferCreateInfo fbi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, render, count, views,
                                 extent.width, extent.height, 1};
  VkFramebuffer frame;
  CHECK(vkCreateFramebuffer(dev, &fbi, NULL, &frame));
  VkRect2D area = {{0, 0}, {extent.width, extent.height}};
  VkPipeline pipe = graphics_pipeline(dev, vertex_path, fragment, entry, render, area, count);

  VkBuffer buffer;
  VkDeviceMemory readback = host_buffer(pd, dev, bytes * count, VK_BUFFER_USAGE_TRANSFER_DST_BIT, NULL, &buffer);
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
  vkCmdBeginRenderPass(cb, &start, VK_SUBPASS_CONTENTS_INLINE);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
  // The paired vertex fixture draws two half-width quads with opposite winding.
  vkCmdDraw(cb, 12, 1, 0, 0);
  vkCmdEndRenderPass(cb);
  for (uint32_t i = 0; i < count; ++i) {
    VkBufferImageCopy copy = {0};
    copy.bufferOffset = i * bytes;
    copy.imageSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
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
  write_memory(dev, readback, bytes * count, output);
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

int main(int argc, char **argv) {
  uint32_t colors = 0;
  if (argc > 1 && !strcmp(argv[1], "--draw")) colors = 1;
  if (argc > 1 && !strcmp(argv[1], "--draw-mrt")) colors = 2;
  const int geometry_shader = colors && argc >= 7 && !strcmp(argv[argc - 1], "--geometry-shader");
  if (geometry_shader) --argc;
  const int vulkan_memory_model = colors && argc == 7 && !strcmp(argv[6], "--vulkan-memory-model");
  if (vulkan_memory_model) --argc;
  if (colors ? (argc != 6 || !*argv[4] || !*argv[5]) : argc < 7) {
    printf("error usage\n");
    return 1;
  }
  const char *spv_path = argv[1], *entry = argv[2];
  uint32_t gx = 0, gy = 0, gz = 0;
  if (!colors) {
    gx = (uint32_t)atoi(argv[3]);
    gy = (uint32_t)atoi(argv[4]);
    gz = (uint32_t)atoi(argv[5]);
  }
  int nb = 0;
  Buf *bufs = calloc((size_t)(argc - 6), sizeof(Buf));
  const char *push_path = NULL, *readback = NULL;
  Res *res = NULL;
  int nr = 0, use_addresses = 0, specialize = 0;
  uint32_t word = 0;
  for (int a = 6; a < argc; a++) {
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
    char *dot = strchr(b, '.');
    if (dot) *dot++ = '\0';
    if ((dot && !descriptor_index(b, &buf->set)) || !descriptor_index(dot ? dot : b, &buf->binding)) {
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
    buf->mode = buf->addresses ? 0 : !strcmp(m, "in") || buf->uniform ? 1 : !strcmp(m, "out") ? 2 : 3;
    strncpy(buf->path, p, sizeof buf->path - 1);
    buf->size = s ? (VkDeviceSize)atoll(s) : 0;
  }

  if (readback && (nr != 1 || res->levels != 1 || res->samples != 1 ||
                   (res->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    !(res->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && res->count == 1)))) {
    printf("error readback needs one single-sample, single-level storage image binding or one texel buffer\n");
    return 1;
  }
  // Binding numbers may have gaps and repeat in different sets, but each pair must be unique.
  for (int i = 0; i < nb + nr; i++) {
    uint32_t set = i < nb ? bufs[i].set : res[i - nb].set;
    uint32_t binding = i < nb ? bufs[i].binding : res[i - nb].binding;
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
    if (qf[i].queueFlags & (colors ? VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT)) {
      qfi = i;
      break;
    }
  if (colors && (!nq || !(qf[qfi].queueFlags & VK_QUEUE_GRAPHICS_BIT))) {
    printf("unavailable no graphics queue\n");
    return VKRUN_UNAVAILABLE;
  }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfi, 1, &prio};
  uint32_t n_dext = 0;
  vkEnumerateDeviceExtensionProperties(pd, NULL, &n_dext, NULL);
  VkExtensionProperties *dprops = calloc(n_dext ? n_dext : 1, sizeof *dprops);
  vkEnumerateDeviceExtensionProperties(pd, NULL, &n_dext, dprops);
  int has_subset = 0;
  for (uint32_t i = 0; i < n_dext; i++)
    if (!strcmp(dprops[i].extensionName, "VK_KHR_portability_subset")) has_subset = 1;
  const char *dexts[] = {"VK_KHR_portability_subset"};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  if (props.apiVersion >= VK_API_VERSION_1_2) {
    features.pNext = &f11;
    f11.pNext = &f12;
    if (props.apiVersion >= VK_API_VERSION_1_3) f12.pNext = &f13;
  }
  if (props.apiVersion >= VK_API_VERSION_1_1) vkGetPhysicalDeviceFeatures2(pd, &features);
  features.features.robustBufferAccess = VK_FALSE;
  f13.robustImageAccess = VK_FALSE;
  // A primitive ID in a fragment shader requires Geometry even without a geometry stage.
  if (geometry_shader && !features.features.geometryShader) {
    printf("unavailable the device has no geometry shader support\n");
    return VKRUN_UNAVAILABLE;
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
  if (!features.features.shaderStorageImageMultisample) {
    for (int i = 0; i < nr; i++) {
      if (res[i].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && res[i].samples > 1) {
        printf("unavailable the device has no multisampled storage images\n");
        return VKRUN_UNAVAILABLE;
      }
    }
  }
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = props.apiVersion >= VK_API_VERSION_1_1 ? &features : NULL;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = has_subset ? 1 : 0;
  dci.ppEnabledExtensionNames = dexts;
  VkDevice dev;
  CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
  VkQueue q;
  vkGetDeviceQueue(dev, qfi, 0, &q);

  if (colors) {
    draw(pd, dev, q, qfi, argv[2], argv[3], argv[4], argv[5], colors);
    return finish(pd, props, 0);
  }
  size_t spv_n = 0;
  uint32_t *spv = read_file(spv_path, &spv_n);
  if (!spv) {
    printf("error cannot read %s\n", spv_path);
    return 1;
  }
  VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spv_n, spv};
  VkShaderModule sm;
  CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));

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
  for (int i = 0; i < nb; i++) {
    lb[i].binding = bufs[i].binding;
    lb[i].descriptorType = bufs[i].uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pool[lb[i].descriptorType] += 1;
  }
  for (int j = 0; j < nr; j++) {
    VkDescriptorSetLayoutBinding *l = &lb[nb + j];
    l->binding = res[j].binding;
    l->descriptorType = (VkDescriptorType)res[j].type;
    l->descriptorCount = res[j].count;
    l->stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pool[res[j].type] += res[j].count;
  }
  VkDescriptorSetLayout *dsl = calloc(n_sets, sizeof *dsl);
  VkDescriptorSetLayoutBinding *in_set = calloc((size_t)(nb + nr + 1), sizeof *in_set);
  for (uint32_t set = 0; set < n_sets; set++) {
    uint32_t count = 0;
    for (int i = 0; i < nb + nr; i++)
      if ((i < nb ? bufs[i].set : res[i - nb].set) == set) in_set[count++] = lb[i];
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
  VkPipeline pipe;
  CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

  for (int i = 0; i < nb; i++) {
    size_t n = 0;
    void *data = NULL;
    if (bufs[i].mode & 1) {
      data = read_file(bufs[i].path, &n);
      if (!data) {
        printf("error cannot read %s\n", bufs[i].path);
        return 1;
      }
      if (!bufs[i].size) bufs[i].size = n;
    }
    if (bufs[i].addresses) bufs[i].size = 8 * (VkDeviceSize)nb;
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
    create_resource(pd, dev, &res[j], readback != NULL);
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
  for (int j = 0; j < nr; j++) upload_resource(cb, &res[j]);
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
