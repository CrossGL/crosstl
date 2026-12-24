The Vulkan compute runtime asks for the version its loader supports, up to 1.3,
instead of always 1.0, and refuses a SPIR-V module that the device can't accept
at that version.
