#include "vulkan_runtime.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <spirv/unified1/spirv.h>
#include <vulkan/vulkan.h>

/*
 *
 * Warning: All of the feature detection and selection code is AI generated and minimaly reviewed.
 *
 */

namespace {
	RuntimeResult runtime_ok() { return RuntimeResult{}; }

	RuntimeResult runtime_fail(RuntimeFailure failure, std::string detail = {}) {
		RuntimeResult out;
		out.failure = failure;
		out.detail	= std::move(detail);
		return out;
	}

	enum class BindingModel : uint8_t {
		Classic,
		PushDescriptor,
		DescriptorBuffer,
		DescriptorHeap,
	};

	struct ResolvedRuntimeConfig {
		BindingModel binding_model			= BindingModel::Classic;
		bool		 enable_bda				= false;
		uint32_t	 required_subgroup_size = 0;
		bool		 require_full_subgroups = false;
		std::string	 gpu_key;
	};

	struct InstanceScope {
		VkInstance instance = VK_NULL_HANDLE;
		~InstanceScope() {
			if (instance != VK_NULL_HANDLE) { vkDestroyInstance(instance, nullptr); }
		}
	};

	ResolvedRuntimeConfig resolve_runtime_config(const RuntimeConfig &config) {
		ResolvedRuntimeConfig cfg = {
				.binding_model			= BindingModel::Classic,
				.enable_bda				= config.enable_bda,
				.required_subgroup_size = config.required_subgroup_size,
				.require_full_subgroups = config.require_full_subgroups,
				.gpu_key				= config.gpu_key,
		};
		switch (config.binding_model) {
			case RuntimeBindingModel::Classic:
				cfg.binding_model = BindingModel::Classic;
				break;
			case RuntimeBindingModel::PushDescriptor:
				cfg.binding_model = BindingModel::PushDescriptor;
				break;
			case RuntimeBindingModel::DescriptorBuffer:
				cfg.binding_model = BindingModel::DescriptorBuffer;
				break;
			case RuntimeBindingModel::DescriptorHeap:
				cfg.binding_model = BindingModel::DescriptorHeap;
				break;
		}
		return cfg;
	}

	int select_compute_queue(VkPhysicalDevice device) {
		uint32_t family_count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, nullptr);
		if (family_count == 0) { return -1; }
		std::vector<VkQueueFamilyProperties> families(family_count);
		vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, families.data());
		for (uint32_t i = 0; i < family_count; ++i) {
			if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U) { return static_cast<int>(i); }
		}
		return -1;
	}

	bool device_supports_extension(VkPhysicalDevice device, const char *extension_name) {
		uint32_t extension_count = 0;
		if (vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, nullptr) != VK_SUCCESS) {
			return false;
		}

		std::vector<VkExtensionProperties> extensions(extension_count);
		if (vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, extensions.data()) != VK_SUCCESS) {
			return false;
		}

		for (const auto &extension: extensions) {
			if (std::strcmp(extension.extensionName, extension_name) == 0) { return true; }
		}
		return false;
	}

	struct ReflectedBinding {
		uint32_t		 set	 = 0;
		uint32_t		 binding = 0;
		VkDescriptorType type	 = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		uint32_t		 count	 = 1;
	};

	struct TypeInfo {
		enum class Kind : uint8_t {
			Unknown,
			Float,
			Int,
			Vector,
			Pointer,
			Struct,
			Array,
			RuntimeArray,
			Sampler,
			Image,
			SampledImage,
			AccelStruct,
		};
		Kind	 kind		   = Kind::Unknown;
		uint32_t elem_type	   = 0;
		uint32_t storage_class = 0;
		uint32_t sampled	   = 0;
		uint32_t length_id	   = 0;
		uint32_t bit_width	   = 0;
		std::vector<uint32_t> member_types;
	};

	struct ComputeExtensionFeatures {
		VkPhysicalDeviceShaderCoreBuiltinsFeaturesARM core_builtins{};
		VkPhysicalDeviceShaderIntegerFunctions2FeaturesINTEL integer_functions{};
		VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT matrix{};
		VkPhysicalDeviceMaintenance8FeaturesKHR maintenance8{};

		ComputeExtensionFeatures() {
			core_builtins.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_FEATURES_ARM;
			integer_functions.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_FUNCTIONS_2_FEATURES_INTEL;
			matrix.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT;
			maintenance8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR;
		}

		bool uses_matrix_operations() const {
			return matrix.cooperativeMatrixConversions || matrix.cooperativeMatrixReductions ||
				   matrix.cooperativeMatrixPerElementOperations || matrix.cooperativeMatrixGetCoordinate;
		}

		void prepend(void *&chain, bool query) {
			auto push = [&](auto &feature) {
				feature.pNext = chain;
				chain = &feature;
			};
			if (query || core_builtins.shaderCoreBuiltins) { push(core_builtins); }
			if (query || integer_functions.shaderIntegerFunctions2) { push(integer_functions); }
			if (query || uses_matrix_operations()) { push(matrix); }
			if (query || maintenance8.maintenance8) { push(maintenance8); }
		}
	};

	struct ShaderRequirements {
		ComputeExtensionFeatures compute_extensions;
		bool uses_signed_remainder = false;
		bool uses_cooperative_matrix_maintenance1 = false;
		bool needs_image_gather_extended = false;
		bool				  needs_int64							  = false;
		bool				  needs_buffer_int64_atomics			  = false;
		bool				  needs_shared_int64_atomics			  = false;
		bool				  needs_int16							  = false;
		bool				  needs_int8							  = false;
		bool				  needs_float16							  = false;
		bool				  needs_float64							  = false;
		bool				  uses_shader_fma						  = false;
		bool				  needs_shader_fma_float16				  = false;
		bool				  needs_shader_fma_float32				  = false;
		bool				  needs_shader_fma_float64				  = false;
		bool				  needs_shader_abort						  = false;
		bool				  needs_shader_split_barrier				  = false;
		bool				  uses_shader_atomic_float				  = false;
		bool				  needs_buffer_float32_atomics			  = false;
		bool				  needs_buffer_float32_atomic_add		  = false;
		bool				  needs_buffer_float64_atomics			  = false;
		bool				  needs_buffer_float64_atomic_add		  = false;
		bool				  needs_shared_float32_atomics			  = false;
		bool				  needs_shared_float32_atomic_add		  = false;
		bool				  needs_shared_float64_atomics			  = false;
		bool				  needs_shared_float64_atomic_add		  = false;
		bool				  needs_image_float32_atomics			  = false;
		bool				  needs_image_float32_atomic_add		  = false;
		bool				  uses_shader_atomic_float2			  = false;
		bool				  needs_buffer_float16_atomic_add	  = false;
		bool				  needs_shared_float16_atomic_add	  = false;
		bool				  needs_buffer_float16_atomic_min_max = false;
		bool				  needs_buffer_float32_atomic_min_max = false;
		bool				  needs_buffer_float64_atomic_min_max = false;
		bool				  needs_shared_float16_atomic_min_max = false;
		bool				  needs_shared_float32_atomic_min_max = false;
		bool				  needs_shared_float64_atomic_min_max = false;
		bool				  needs_image_float32_atomic_min_max  = false;
		bool				  needs_shader_float16_vector_atomics	  = false;
		bool				  needs_shader_image_int64_atomics		  = false;
		bool				  needs_shader_uniform_buffer_unsized_array = false;
		bool				  needs_shader_float_controls2			  = false;
		bool				  needs_scalar_block_layout			  = false;
		bool				  needs_shader_subgroup_extended_types = false;
		bool				  uses_spv_8bit_storage				  = false;
		bool				  uses_spv_16bit_storage				  = false;
		bool				  uses_storage_buffer_storage_class	  = false;
		bool				  uses_descriptor_indexing			  = false;
		bool				  uses_vulkan_memory_model			  = false;
		bool				  uses_device_group					  = false;
		bool				  uses_non_semantic_info				  = false;
		bool				  uses_legacy_subgroup_ballot		  = false;
		bool				  uses_legacy_subgroup_vote			  = false;
		uint8_t				  denorm_preserve_widths				  = 0;
		uint8_t				  denorm_flush_to_zero_widths		  = 0;
		uint8_t				  signed_zero_inf_nan_preserve_widths = 0;
		uint8_t				  rounding_mode_rte_widths			  = 0;
		uint8_t				  rounding_mode_rtz_widths			  = 0;
		bool				  needs_shader_expect_assume			  = false;
		bool				  needs_compute_derivative_group_quads	  = false;
		bool				  needs_compute_derivative_group_linear	  = false;
		bool				  needs_shader_maximal_reconvergence	  = false;
		bool				  needs_shader_quad_control				  = false;
		bool				  needs_shader_subgroup_uniform_control_flow = false;
		bool				  needs_zero_initialize_workgroup_memory	  = false;
		bool				  needs_storage_buffer_8bit				  = false;
		bool				  needs_uniform_storage_buffer_8bit		  = false;
		bool				  needs_storage_push_constant_8bit		  = false;
		bool				  needs_storage_buffer_16bit			  = false;
		bool				  needs_uniform_storage_buffer_16bit	  = false;
		bool				  needs_storage_push_constant_16bit		  = false;
		bool				  needs_runtime_descriptor_array		  = false;
		bool				  needs_uniform_buffer_array_nonuniform	  = false;
		bool				  needs_sampled_image_array_nonuniform	  = false;
		bool				  needs_storage_buffer_array_nonuniform	  = false;
		bool				  needs_storage_image_array_nonuniform	  = false;
		bool				  needs_input_attachment_array_nonuniform = false;
		bool				  needs_uniform_texel_buffer_array_dynamic = false;
		bool				  needs_storage_texel_buffer_array_dynamic = false;
		bool				  needs_uniform_texel_buffer_array_nonuniform = false;
		bool				  needs_storage_texel_buffer_array_nonuniform = false;
		bool				  needs_physical_storage_buffer_addresses = false;
		bool				  needs_shader_untyped_pointers			  = false;
		bool				  needs_descriptor_heap					  = false;
		bool				  needs_integer_dot_product				  = false;
		bool				  needs_vulkan_memory_model				  = false;
		bool				  needs_vulkan_memory_model_device_scope  = false;
		bool				  needs_variable_pointers_storage_buffer  = false;
		bool				  needs_variable_pointers				  = false;
		bool				  needs_workgroup_memory_explicit_layout  = false;
		bool				  needs_workgroup_memory_explicit_layout_scalar = false;
		bool				  needs_workgroup_memory_explicit_layout_8bit	 = false;
		bool				  needs_workgroup_memory_explicit_layout_16bit = false;
		bool				  needs_shader_constant_data			  = false;
		bool				  needs_shader_replicated_composites	  = false;
		bool				  needs_shader_relaxed_extended_instruction = false;
		bool				  needs_bfloat16_type					  = false;
		bool				  needs_bfloat16_dot_product			  = false;
		bool				  needs_bfloat16_cooperative_matrix		  = false;
		bool				  needs_ray_query						  = false;
		bool				  needs_ray_tracing_maintenance1	  = false;
		bool				  needs_ray_query_position_fetch	  = false;
		bool				  needs_shader_float8				  = false;
		bool				  needs_shader_float8_cooperative_matrix = false;
		bool				  uses_shader_clock						  = false;
		bool				  needs_shader_device_clock				  = false;
		bool				  needs_shader_subgroup_clock			  = false;
		bool				  uses_cooperative_matrix				  = false;
		uint32_t			  required_subgroup_ops					  = 0;
		std::set<std::string> unhandled_extensions;
		std::set<uint32_t>	  unhandled_capabilities;
	};

	uint16_t non_gather_image_operand_index(uint16_t op) {
		// Gather already permits a dynamic offset without maintenance8.
		switch (op) {
			case SpvOpImageSampleImplicitLod:
			case SpvOpImageSampleExplicitLod:
			case SpvOpImageSampleProjImplicitLod:
			case SpvOpImageSampleProjExplicitLod:
			case SpvOpImageFetch:
			case SpvOpImageRead:
			case SpvOpImageSparseSampleImplicitLod:
			case SpvOpImageSparseSampleExplicitLod:
			case SpvOpImageSparseSampleProjImplicitLod:
			case SpvOpImageSparseSampleProjExplicitLod:
			case SpvOpImageSparseFetch:
			case SpvOpImageSparseRead:
				return 5;
			case SpvOpImageSampleDrefImplicitLod:
			case SpvOpImageSampleDrefExplicitLod:
			case SpvOpImageSampleProjDrefImplicitLod:
			case SpvOpImageSampleProjDrefExplicitLod:
			case SpvOpImageSparseSampleDrefImplicitLod:
			case SpvOpImageSparseSampleDrefExplicitLod:
			case SpvOpImageSparseSampleProjDrefImplicitLod:
			case SpvOpImageSparseSampleProjDrefExplicitLod:
				return 6;
			case SpvOpImageWrite:
				return 4;
			default:
				return 0;
		}
	}

	std::string decode_spirv_string(const uint32_t *words, uint16_t word_count) {
		std::string out;
		for (uint16_t i = 0; i < word_count; ++i) {
			uint32_t const w = words[i];
			for (int byte = 0; byte < 4; ++byte) {
				char const c = static_cast<char>((w >> (byte * 8)) & 0xFFU);
				if (c == '\0') { return out; }
				out.push_back(c);
			}
		}
		return out;
	}

	std::string_view capability_name(uint32_t cap) {
		using namespace std::string_view_literals;

		switch (cap) {
			case SpvCapabilityMatrix:
				return "Matrix"sv;
			case SpvCapabilityShader:
				return "Shader"sv;
			case SpvCapabilityImageQuery:
				return "ImageQuery"sv;
			case SpvCapabilityDerivativeControl:
				return "DerivativeControl"sv;
			case SpvCapabilityInt64:
				return "Int64"sv;
			case SpvCapabilityInt16:
				return "Int16"sv;
			case SpvCapabilityInt8:
				return "Int8"sv;
			case SpvCapabilityFloat16:
				return "Float16"sv;
			case SpvCapabilityFloat64:
				return "Float64"sv;
			case SpvCapabilityFMAKHR:
				return "FMAKHR"sv;
			case SpvCapabilityAbortKHR:
				return "AbortKHR"sv;
			case SpvCapabilitySplitBarrierINTEL:
				return "SplitBarrierEXT"sv;
			case SpvCapabilityAtomicFloat32AddEXT:
				return "AtomicFloat32AddEXT"sv;
			case SpvCapabilityAtomicFloat64AddEXT:
				return "AtomicFloat64AddEXT"sv;
			case SpvCapabilityAtomicFloat16AddEXT:
				return "AtomicFloat16AddEXT"sv;
			case SpvCapabilityAtomicFloat16MinMaxEXT:
				return "AtomicFloat16MinMaxEXT"sv;
			case SpvCapabilityAtomicFloat32MinMaxEXT:
				return "AtomicFloat32MinMaxEXT"sv;
			case SpvCapabilityAtomicFloat64MinMaxEXT:
				return "AtomicFloat64MinMaxEXT"sv;
			case SpvCapabilityAtomicFloat16VectorNV:
				return "AtomicFloat16VectorNV"sv;
			case SpvCapabilityInt64ImageEXT:
				return "Int64ImageEXT"sv;
			case SpvCapabilityStorageBuffer8BitAccess:
				return "StorageBuffer8BitAccess"sv;
			case SpvCapabilityUniformAndStorageBuffer8BitAccess:
				return "UniformAndStorageBuffer8BitAccess"sv;
			case SpvCapabilityStoragePushConstant8:
				return "StoragePushConstant8"sv;
			case SpvCapabilityStorageBuffer16BitAccess:
				return "StorageBuffer16BitAccess"sv;
			case SpvCapabilityUniformAndStorageBuffer16BitAccess:
				return "UniformAndStorageBuffer16BitAccess"sv;
			case SpvCapabilityStoragePushConstant16:
				return "StoragePushConstant16"sv;
			case SpvCapabilityDenormPreserve:
				return "DenormPreserve"sv;
			case SpvCapabilityDenormFlushToZero:
				return "DenormFlushToZero"sv;
			case SpvCapabilitySignedZeroInfNanPreserve:
				return "SignedZeroInfNanPreserve"sv;
			case SpvCapabilityRoundingModeRTE:
				return "RoundingModeRTE"sv;
			case SpvCapabilityRoundingModeRTZ:
				return "RoundingModeRTZ"sv;
			case SpvCapabilityRuntimeDescriptorArray:
				return "RuntimeDescriptorArray"sv;
			case SpvCapabilityUniformBufferArrayNonUniformIndexing:
				return "UniformBufferArrayNonUniformIndexing"sv;
			case SpvCapabilitySampledImageArrayNonUniformIndexing:
				return "SampledImageArrayNonUniformIndexing"sv;
			case SpvCapabilityStorageBufferArrayNonUniformIndexing:
				return "StorageBufferArrayNonUniformIndexing"sv;
			case SpvCapabilityStorageImageArrayNonUniformIndexing:
				return "StorageImageArrayNonUniformIndexing"sv;
			case SpvCapabilityInputAttachmentArrayNonUniformIndexing:
				return "InputAttachmentArrayNonUniformIndexing"sv;
			case SpvCapabilityUniformTexelBufferArrayDynamicIndexing:
				return "UniformTexelBufferArrayDynamicIndexing"sv;
			case SpvCapabilityStorageTexelBufferArrayDynamicIndexing:
				return "StorageTexelBufferArrayDynamicIndexing"sv;
			case SpvCapabilityUniformTexelBufferArrayNonUniformIndexing:
				return "UniformTexelBufferArrayNonUniformIndexing"sv;
			case SpvCapabilityStorageTexelBufferArrayNonUniformIndexing:
				return "StorageTexelBufferArrayNonUniformIndexing"sv;
			case SpvCapabilityPhysicalStorageBufferAddresses:
				return "PhysicalStorageBufferAddresses"sv;
			case SpvCapabilityUntypedPointersKHR:
				return "UntypedPointersKHR"sv;
			case SpvCapabilityDescriptorHeapEXT:
				return "DescriptorHeapEXT"sv;
			case SpvCapabilityExpectAssumeKHR:
				return "ExpectAssumeKHR"sv;
			case SpvCapabilityShaderNonUniform:
				return "ShaderNonUniform"sv;
			case SpvCapabilityShaderClockKHR:
				return "ShaderClockKHR"sv;
			case SpvCapabilityFloatControls2:
				return "FloatControls2"sv;
			case SpvCapabilityCooperativeMatrixKHR:
				return "CooperativeMatrixKHR"sv;
			case SpvCapabilityBFloat16TypeKHR:
				return "BFloat16TypeKHR"sv;
			case SpvCapabilityBFloat16DotProductKHR:
				return "BFloat16DotProductKHR"sv;
			case SpvCapabilityBFloat16CooperativeMatrixKHR:
				return "BFloat16CooperativeMatrixKHR"sv;
			case SpvCapabilityRayQueryProvisionalKHR:
				return "RayQueryProvisionalKHR"sv;
			case SpvCapabilityRayQueryKHR:
				return "RayQueryKHR"sv;
			case SpvCapabilityRayCullMaskKHR:
				return "RayCullMaskKHR"sv;
			case SpvCapabilityRayTraversalPrimitiveCullingKHR:
				return "RayTraversalPrimitiveCullingKHR"sv;
			case SpvCapabilityRayQueryPositionFetchKHR:
				return "RayQueryPositionFetchKHR"sv;
			case SpvCapabilityFloat8EXT:
				return "Float8EXT"sv;
			case SpvCapabilityFloat8CooperativeMatrixEXT:
				return "Float8CooperativeMatrixEXT"sv;
			case SpvCapabilityDeviceGroup:
				return "DeviceGroup"sv;
			case SpvCapabilitySubgroupBallotKHR:
				return "SubgroupBallotKHR"sv;
			case SpvCapabilitySubgroupVoteKHR:
				return "SubgroupVoteKHR"sv;
			case SpvCapabilityVariablePointersStorageBuffer:
				return "VariablePointersStorageBuffer"sv;
			case SpvCapabilityWorkgroupMemoryExplicitLayoutKHR:
				return "WorkgroupMemoryExplicitLayoutKHR"sv;
			case SpvCapabilityWorkgroupMemoryExplicitLayout8BitAccessKHR:
				return "WorkgroupMemoryExplicitLayout8BitAccessKHR"sv;
			case SpvCapabilityWorkgroupMemoryExplicitLayout16BitAccessKHR:
				return "WorkgroupMemoryExplicitLayout16BitAccessKHR"sv;
			case SpvCapabilityComputeDerivativeGroupQuadsKHR:
				return "ComputeDerivativeGroupQuadsKHR"sv;
			case SpvCapabilityComputeDerivativeGroupLinearKHR:
				return "ComputeDerivativeGroupLinearKHR"sv;
			case SpvCapabilityQuadControlKHR:
				return "QuadControlKHR"sv;
			case SpvCapabilityConstantDataKHR:
				return "ConstantDataKHR"sv;
			case SpvCapabilityReplicatedCompositesEXT:
				return "ReplicatedCompositesEXT"sv;
			case SpvCapabilityDotProductInputAll:
				return "DotProductInputAll"sv;
			case SpvCapabilityDotProductInput4x8Bit:
				return "DotProductInput4x8Bit"sv;
			case SpvCapabilityDotProductInput4x8BitPacked:
				return "DotProductInput4x8BitPacked"sv;
			case SpvCapabilityDotProduct:
				return "DotProduct"sv;
			case SpvCapabilityVulkanMemoryModel:
				return "VulkanMemoryModel"sv;
			case SpvCapabilityVulkanMemoryModelDeviceScope:
				return "VulkanMemoryModelDeviceScope"sv;
			case SpvCapabilityGroupNonUniform:
				return "GroupNonUniform"sv;
			case SpvCapabilityGroupNonUniformVote:
				return "GroupNonUniformVote"sv;
			case SpvCapabilityGroupNonUniformArithmetic:
				return "GroupNonUniformArithmetic"sv;
			case SpvCapabilityGroupNonUniformBallot:
				return "GroupNonUniformBallot"sv;
			case SpvCapabilityGroupNonUniformShuffle:
				return "GroupNonUniformShuffle"sv;
			case SpvCapabilityGroupNonUniformShuffleRelative:
				return "GroupNonUniformShuffleRelative"sv;
			case SpvCapabilityGroupNonUniformClustered:
				return "GroupNonUniformClustered"sv;
			case SpvCapabilityGroupNonUniformQuad:
				return "GroupNonUniformQuad"sv;
			case SpvCapabilityGroupNonUniformPartitionedEXT:
				return "GroupNonUniformPartitionedEXT"sv;
			case SpvCapabilityGroupNonUniformRotateKHR:
				return "GroupNonUniformRotateKHR"sv;
			default:
				return "UnknownCapability"sv;
		}
	}

	std::string format_unhandled_capabilities(const std::set<uint32_t> &caps) {
		if (caps.empty()) { return {}; }
		std::string out;
		bool		first = true;
		for (uint32_t const cap: caps) {
			if (!first) { out += ", "; }
			first = false;
			out += fmt::format("{}({})", capability_name(cap), cap);
		}
		return out;
	}

	std::string format_unhandled_extensions(const std::set<std::string> &exts) {
		if (exts.empty()) { return {}; }
		std::string out;
		bool		first = true;
		for (const std::string &ext: exts) {
			if (!first) { out += ", "; }
			first = false;
			out += ext;
		}
		return out;
	}

	ShaderRequirements analyze_spirv_requirements(const std::vector<uint32_t> &spirv) {
		ShaderRequirements req;
		if (spirv.size() < 5) { return req; }

		std::unordered_map<uint32_t, uint32_t> constants;
		std::vector<uint32_t>				   read_clock_scope_ids;
		std::unordered_map<uint32_t, TypeInfo> types;
		std::unordered_map<uint32_t, uint32_t> value_types;
		std::set<uint32_t>					   block_structs;
		struct VariableInfo {
			uint32_t pointer_type  = 0;
			uint32_t storage_class = 0;
		};
		std::vector<VariableInfo> variables;

		auto mark_shader_fma_width = [&](uint32_t type_id) {
			req.uses_shader_fma = true;
			auto const type_it = types.find(type_id);
			if (type_it == types.end() || type_it->second.kind != TypeInfo::Kind::Float) { return; }
			switch (type_it->second.bit_width) {
				case 16:
					req.needs_shader_fma_float16 = true;
					break;
				case 32:
					req.needs_shader_fma_float32 = true;
					break;
				case 64:
					req.needs_shader_fma_float64 = true;
					break;
				default:
					break;
			}
		};
		auto float_width_bit = [](uint32_t width) -> uint8_t {
			switch (width) {
				case 16: return 1U;
				case 32: return 2U;
				case 64: return 4U;
				default: return 0U;
			}
		};

		auto pointer_storage_class = [&](uint32_t pointer_id) -> std::optional<uint32_t> {
			auto const value_it = value_types.find(pointer_id);
			if (value_it == value_types.end()) { return std::nullopt; }
			auto const type_it = types.find(value_it->second);
			if (type_it == types.end() || type_it->second.kind != TypeInfo::Kind::Pointer) {
				return std::nullopt;
			}
			return type_it->second.storage_class;
		};

		auto mark_atomic_float = [&](uint32_t type_id, uint32_t pointer_id, bool add) {
			auto const type_it = types.find(type_id);
			if (type_it == types.end() || type_it->second.kind != TypeInfo::Kind::Float) { return; }
			uint32_t const width = type_it->second.bit_width;
			std::optional<uint32_t> const storage = pointer_storage_class(pointer_id);
			bool const is_shared = storage.has_value() && *storage == SpvStorageClassWorkgroup;
			bool const is_image  = storage.has_value() && *storage == SpvStorageClassImage;
			bool const is_buffer = storage.has_value() && !is_shared && !is_image;
			if (width == 16 && add) {
				req.uses_shader_atomic_float2 = true;
				if (!storage.has_value() || is_buffer) { req.needs_buffer_float16_atomic_add = true; }
				if (!storage.has_value() || is_shared) { req.needs_shared_float16_atomic_add = true; }
				return;
			}
			if (width != 32 && width != 64) { return; }

			req.uses_shader_atomic_float = true;

			if (width == 32) {
				if (!storage.has_value() || is_buffer) {
					req.needs_buffer_float32_atomics |= !add;
					req.needs_buffer_float32_atomic_add |= add;
				}
				if (!storage.has_value() || is_shared) {
					req.needs_shared_float32_atomics |= !add;
					req.needs_shared_float32_atomic_add |= add;
				}
				if (!storage.has_value() || is_image) {
					req.needs_image_float32_atomics |= !add;
					req.needs_image_float32_atomic_add |= add;
				}
			} else {
				if (!storage.has_value() || is_buffer) {
					req.needs_buffer_float64_atomics |= !add;
					req.needs_buffer_float64_atomic_add |= add;
				}
				if (!storage.has_value() || is_shared) {
					req.needs_shared_float64_atomics |= !add;
					req.needs_shared_float64_atomic_add |= add;
				}
			}
		};

		auto mark_atomic_float_min_max = [&](uint32_t type_id, uint32_t pointer_id) {
			auto const type_it = types.find(type_id);
			if (type_it == types.end() || type_it->second.kind != TypeInfo::Kind::Float) { return; }
			std::optional<uint32_t> const storage = pointer_storage_class(pointer_id);
			bool const is_shared = storage.has_value() && *storage == SpvStorageClassWorkgroup;
			bool const is_image  = storage.has_value() && *storage == SpvStorageClassImage;
			bool const is_buffer = storage.has_value() && !is_shared && !is_image;
			req.uses_shader_atomic_float2 = true;
			switch (type_it->second.bit_width) {
				case 16:
					if (!storage.has_value() || is_buffer) { req.needs_buffer_float16_atomic_min_max = true; }
					if (!storage.has_value() || is_shared) { req.needs_shared_float16_atomic_min_max = true; }
					break;
				case 32:
					if (!storage.has_value() || is_buffer) { req.needs_buffer_float32_atomic_min_max = true; }
					if (!storage.has_value() || is_shared) { req.needs_shared_float32_atomic_min_max = true; }
					if (!storage.has_value() || is_image) { req.needs_image_float32_atomic_min_max = true; }
					break;
				case 64:
					if (!storage.has_value() || is_buffer) { req.needs_buffer_float64_atomic_min_max = true; }
					if (!storage.has_value() || is_shared) { req.needs_shared_float64_atomic_min_max = true; }
					break;
				default:
					break;
			}
		};

		auto mark_atomic_int64 = [&](uint32_t type_id, uint32_t pointer_id) {
			auto const type_it = types.find(type_id);
			if (type_it == types.end() || type_it->second.kind != TypeInfo::Kind::Int ||
				type_it->second.bit_width != 64) {
				return;
			}
			std::optional<uint32_t> const storage = pointer_storage_class(pointer_id);
			bool const is_shared = storage.has_value() && *storage == SpvStorageClassWorkgroup;
			if (!storage.has_value() || !is_shared) { req.needs_buffer_int64_atomics = true; }
			if (!storage.has_value() || is_shared) { req.needs_shared_int64_atomics = true; }
		};

		auto type_is_subgroup_extended = [&](uint32_t type_id) {
			auto type_it = types.find(type_id);
			if (type_it == types.end()) { return false; }
			if (type_it->second.kind == TypeInfo::Kind::Vector) {
				type_it = types.find(type_it->second.elem_type);
				if (type_it == types.end()) { return false; }
			}
			return (type_it->second.kind == TypeInfo::Kind::Int && type_it->second.bit_width != 32) ||
				   (type_it->second.kind == TypeInfo::Kind::Float && type_it->second.bit_width != 32);
		};

		size_t idx = 5;
		while (idx < spirv.size()) {
			uint32_t const word0 = spirv[idx];
			auto const	   wc	 = static_cast<uint16_t>(word0 >> 16);
			auto const	   op	 = static_cast<uint16_t>(word0 & 0xFFFFU);
			if (wc == 0 || idx + wc > spirv.size()) { break; }
			const uint32_t *w = &spirv[idx];

			if (op == SpvOpCapability && wc >= 2) {
				switch (w[1]) {
				case SpvCapabilityMatrix:
				case SpvCapabilityShader:
				case SpvCapabilityImageQuery:
				case SpvCapabilityDerivativeControl:
				case SpvCapabilityDenormPreserve:
				case SpvCapabilityDenormFlushToZero:
				case SpvCapabilitySignedZeroInfNanPreserve:
				case SpvCapabilityRoundingModeRTE:
				case SpvCapabilityRoundingModeRTZ:
				case SpvCapabilityDeviceGroup:
					// Core Vulkan 1.0 shader capability with no optional device feature.
					break;
					case SpvCapabilityGroupNonUniform:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						break;
					case SpvCapabilityInt64:
						req.needs_int64 = true;
						break;
					case SpvCapabilityInt64Atomics:
						// Marker capability. Int64ImageEXT selects the extension feature
						// required by the newly supported image-atomic path.
						break;
					case SpvCapabilityInt16:
						req.needs_int16 = true;
						break;
					case SpvCapabilityInt8:
						req.needs_int8 = true;
						break;
					case SpvCapabilityFloat16:
						req.needs_float16 = true;
						break;
					case SpvCapabilityFloat64:
						req.needs_float64 = true;
						break;
					case SpvCapabilityShaderClockKHR:
						req.uses_shader_clock = true;
						break;
					case SpvCapabilityFMAKHR:
						req.uses_shader_fma = true;
						break;
					case SpvCapabilityAbortKHR:
						req.needs_shader_abort = true;
						break;
					case SpvCapabilitySplitBarrierINTEL:
						req.needs_shader_split_barrier = true;
						break;
					case SpvCapabilityAtomicFloat32AddEXT:
					case SpvCapabilityAtomicFloat64AddEXT:
						req.uses_shader_atomic_float = true;
						break;
					case SpvCapabilityAtomicFloat16AddEXT:
						req.uses_shader_atomic_float2 = true;
						break;
					case SpvCapabilityAtomicFloat16MinMaxEXT:
					case SpvCapabilityAtomicFloat32MinMaxEXT:
					case SpvCapabilityAtomicFloat64MinMaxEXT:
						req.uses_shader_atomic_float2 = true;
						break;
					case SpvCapabilityAtomicFloat16VectorNV:
						req.needs_shader_float16_vector_atomics = true;
						break;
					case SpvCapabilityInt64ImageEXT:
						req.needs_shader_image_int64_atomics = true;
						break;
					case SpvCapabilityFloatControls2:
						req.needs_shader_float_controls2 = true;
						break;
					case SpvCapabilityComputeDerivativeGroupQuadsKHR:
						req.needs_compute_derivative_group_quads = true;
						break;
					case SpvCapabilityComputeDerivativeGroupLinearKHR:
						req.needs_compute_derivative_group_linear = true;
						break;
					case SpvCapabilityQuadControlKHR:
						req.needs_shader_quad_control = true;
						break;
					case SpvCapabilityStorageBuffer8BitAccess:
						req.needs_storage_buffer_8bit = true;
						break;
					case SpvCapabilityUniformAndStorageBuffer8BitAccess:
						req.needs_uniform_storage_buffer_8bit = true;
						break;
					case SpvCapabilityStoragePushConstant8:
						req.needs_storage_push_constant_8bit = true;
						break;
					case SpvCapabilityStorageBuffer16BitAccess:
						req.needs_storage_buffer_16bit = true;
						break;
					case SpvCapabilityUniformAndStorageBuffer16BitAccess:
						req.needs_uniform_storage_buffer_16bit = true;
						break;
					case SpvCapabilityStoragePushConstant16:
						req.needs_storage_push_constant_16bit = true;
						break;
					case SpvCapabilityRuntimeDescriptorArray:
						req.needs_runtime_descriptor_array = true;
						break;
					case SpvCapabilityShaderNonUniform:
						// Marker capability for non-uniform indexing model; specific indexed
						// capabilities below drive concrete feature requirements.
						break;
					case SpvCapabilityUniformBufferArrayNonUniformIndexing:
						req.needs_uniform_buffer_array_nonuniform = true;
						break;
					case SpvCapabilitySampledImageArrayNonUniformIndexing:
						req.needs_sampled_image_array_nonuniform = true;
						break;
					case SpvCapabilityStorageBufferArrayNonUniformIndexing:
						req.needs_storage_buffer_array_nonuniform = true;
						break;
					case SpvCapabilityStorageImageArrayNonUniformIndexing:
						req.needs_storage_image_array_nonuniform = true;
						break;
					case SpvCapabilityInputAttachmentArrayNonUniformIndexing:
						req.needs_input_attachment_array_nonuniform = true;
						break;
					case SpvCapabilityUniformTexelBufferArrayDynamicIndexing:
						req.needs_uniform_texel_buffer_array_dynamic = true;
						break;
					case SpvCapabilityStorageTexelBufferArrayDynamicIndexing:
						req.needs_storage_texel_buffer_array_dynamic = true;
						break;
					case SpvCapabilityUniformTexelBufferArrayNonUniformIndexing:
						req.needs_uniform_texel_buffer_array_nonuniform = true;
						break;
					case SpvCapabilityStorageTexelBufferArrayNonUniformIndexing:
						req.needs_storage_texel_buffer_array_nonuniform = true;
						break;
					case SpvCapabilityPhysicalStorageBufferAddresses:
						req.needs_physical_storage_buffer_addresses = true;
						break;
					case SpvCapabilityUntypedPointersKHR:
						req.needs_shader_untyped_pointers = true;
						break;
					case SpvCapabilityDescriptorHeapEXT:
						req.needs_descriptor_heap		  = true;
						req.needs_shader_untyped_pointers = true;
						break;
					case SpvCapabilityExpectAssumeKHR:
						req.needs_shader_expect_assume = true;
						break;
					case SpvCapabilityDotProductInputAll:
					case SpvCapabilityDotProductInput4x8Bit:
					case SpvCapabilityDotProductInput4x8BitPacked:
					case SpvCapabilityDotProduct:
						req.needs_integer_dot_product = true;
						break;
					case SpvCapabilityVulkanMemoryModel:
						req.needs_vulkan_memory_model = true;
						break;
					case SpvCapabilityVulkanMemoryModelDeviceScope:
						req.needs_vulkan_memory_model			   = true;
						req.needs_vulkan_memory_model_device_scope = true;
						break;
					case SpvCapabilityVariablePointersStorageBuffer:
						req.needs_variable_pointers_storage_buffer = true;
						break;
					case SpvCapabilityVariablePointers:
						req.needs_variable_pointers_storage_buffer = true;
						req.needs_variable_pointers				= true;
						break;
					case SpvCapabilityWorkgroupMemoryExplicitLayoutKHR:
						req.needs_workgroup_memory_explicit_layout = true;
						break;
					case SpvCapabilityWorkgroupMemoryExplicitLayout8BitAccessKHR:
						req.needs_workgroup_memory_explicit_layout		= true;
						req.needs_workgroup_memory_explicit_layout_8bit = true;
						break;
					case SpvCapabilityWorkgroupMemoryExplicitLayout16BitAccessKHR:
						req.needs_workgroup_memory_explicit_layout		 = true;
						req.needs_workgroup_memory_explicit_layout_16bit = true;
						break;
					case SpvCapabilityConstantDataKHR:
						req.needs_shader_constant_data = true;
						break;
					case SpvCapabilityReplicatedCompositesEXT:
						req.needs_shader_replicated_composites = true;
						break;
					case SpvCapabilityBFloat16TypeKHR:
						req.needs_bfloat16_type = true;
						break;
					case SpvCapabilityBFloat16DotProductKHR:
						req.needs_bfloat16_dot_product = true;
						break;
					case SpvCapabilityBFloat16CooperativeMatrixKHR:
						req.needs_bfloat16_cooperative_matrix = true;
						req.uses_cooperative_matrix			  = true;
						break;
					case SpvCapabilityRayQueryProvisionalKHR:
					case SpvCapabilityRayQueryKHR:
					case SpvCapabilityRayTraversalPrimitiveCullingKHR:
						req.needs_ray_query = true;
						break;
					case SpvCapabilityRayCullMaskKHR:
						req.needs_ray_query = true;
						req.needs_ray_tracing_maintenance1 = true;
						break;
					case SpvCapabilityRayQueryPositionFetchKHR:
						req.needs_ray_query = true;
						req.needs_ray_query_position_fetch = true;
						break;
					case SpvCapabilityFloat8EXT:
						req.needs_shader_float8 = true;
						break;
					case SpvCapabilityFloat8CooperativeMatrixEXT:
						req.needs_shader_float8_cooperative_matrix = true;
						req.uses_cooperative_matrix = true;
						break;
					case SpvCapabilityCooperativeMatrixKHR:
						req.uses_cooperative_matrix = true;
						break;
					case SpvCapabilityImageGatherExtended:
						req.needs_image_gather_extended = true;
						break;
					case SpvCapabilityCoreBuiltinsARM:
						req.compute_extensions.core_builtins.shaderCoreBuiltins = VK_TRUE;
						break;
					case SpvCapabilityIntegerFunctions2INTEL:
						req.compute_extensions.integer_functions.shaderIntegerFunctions2 = VK_TRUE;
						break;
					case SpvCapabilityCooperativeMatrixConversionsEXT:
						req.compute_extensions.matrix.cooperativeMatrixConversions = VK_TRUE;
						break;
					case SpvCapabilityCooperativeMatrixReductionsEXT:
						req.compute_extensions.matrix.cooperativeMatrixReductions = VK_TRUE;
						break;
					case SpvCapabilityCooperativeMatrixPerElementOperationsEXT:
						req.compute_extensions.matrix.cooperativeMatrixPerElementOperations = VK_TRUE;
						break;
					case SpvCapabilityCooperativeMatrixGetCoordinateEXT:
						req.compute_extensions.matrix.cooperativeMatrixGetCoordinate = VK_TRUE;
						break;
					case SpvCapabilityGroupNonUniformVote:
					case SpvCapabilitySubgroupVoteKHR:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_VOTE_BIT;
						break;
					case SpvCapabilityGroupNonUniformArithmetic:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
						break;
					case SpvCapabilityGroupNonUniformBallot:
					case SpvCapabilitySubgroupBallotKHR:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BALLOT_BIT;
						break;
					case SpvCapabilityGroupNonUniformShuffle:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
						break;
					case SpvCapabilityGroupNonUniformShuffleRelative:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
						break;
					case SpvCapabilityGroupNonUniformClustered:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
						break;
					case SpvCapabilityGroupNonUniformQuad:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_QUAD_BIT;
						break;
					case SpvCapabilityGroupNonUniformPartitionedEXT:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_PARTITIONED_BIT_EXT;
						break;
					case SpvCapabilityGroupNonUniformRotateKHR:
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
						req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_ROTATE_BIT;
						break;
					default:
						req.unhandled_capabilities.insert(w[1]);
						break;
				}
			} else if (op == SpvOpExecutionMode && wc >= 3) {
				if (w[2] == SpvExecutionModeSubgroupUniformControlFlowKHR) {
					req.needs_shader_subgroup_uniform_control_flow = true;
				} else if (w[2] == SpvExecutionModeMaximallyReconvergesKHR) {
					req.needs_shader_maximal_reconvergence = true;
				} else if (wc >= 4 && w[2] == SpvExecutionModeDenormPreserve) {
					req.denorm_preserve_widths |= float_width_bit(w[3]);
				} else if (wc >= 4 && w[2] == SpvExecutionModeDenormFlushToZero) {
					req.denorm_flush_to_zero_widths |= float_width_bit(w[3]);
				} else if (wc >= 4 && w[2] == SpvExecutionModeSignedZeroInfNanPreserve) {
					req.signed_zero_inf_nan_preserve_widths |= float_width_bit(w[3]);
				} else if (wc >= 4 && w[2] == SpvExecutionModeRoundingModeRTE) {
					req.rounding_mode_rte_widths |= float_width_bit(w[3]);
				} else if (wc >= 4 && w[2] == SpvExecutionModeRoundingModeRTZ) {
					req.rounding_mode_rtz_widths |= float_width_bit(w[3]);
				}
			} else if (op == SpvOpGroupNonUniformRotateKHR) {
				req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_BASIC_BIT;
				req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_ROTATE_BIT;
				if (wc >= 7) { req.required_subgroup_ops |= VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT; }
			} else if (op == SpvOpSourceExtension && wc >= 2) {
				std::string const ext = decode_spirv_string(&w[1], static_cast<uint16_t>(wc - 1));
				if (ext == "GL_EXT_scalar_block_layout") { req.needs_scalar_block_layout = true; }
			} else if (op == SpvOpExtension && wc >= 2) {
				std::string const ext = decode_spirv_string(&w[1], static_cast<uint16_t>(wc - 1));
				if (ext == "SPV_KHR_shader_clock") {
					req.uses_shader_clock = true;
				} else if (ext == "SPV_KHR_8bit_storage") {
					req.uses_spv_8bit_storage = true;
				} else if (ext == "SPV_KHR_16bit_storage") {
					req.uses_spv_16bit_storage = true;
				} else if (ext == "SPV_KHR_float_controls") {
					// Capabilities and execution modes carry the concrete requirements.
				} else if (ext == "SPV_KHR_non_semantic_info") {
					req.uses_non_semantic_info = true;
				} else if (ext == "SPV_KHR_device_group") {
					req.uses_device_group = true;
				} else if (ext == "SPV_KHR_cooperative_matrix") {
					req.uses_cooperative_matrix = true;
				} else if (ext == "SPV_EXT_cooperative_matrix_maintenance1") {
					req.uses_cooperative_matrix = true;
					req.uses_cooperative_matrix_maintenance1 = true;
				} else if (ext == "SPV_ARM_core_builtins") {
					req.compute_extensions.core_builtins.shaderCoreBuiltins = VK_TRUE;
				} else if (ext == "SPV_INTEL_shader_integer_functions2") {
					req.compute_extensions.integer_functions.shaderIntegerFunctions2 = VK_TRUE;
				} else if (ext == "SPV_KHR_integer_dot_product") {
					req.needs_integer_dot_product = true;
				} else if (ext == "SPV_KHR_bfloat16") {
					// Fine to accept extension here; capability parsing determines exact feature bits.
				} else if (ext == "SPV_KHR_storage_buffer_storage_class") {
					req.uses_storage_buffer_storage_class = true;
				} else if (ext == "SPV_EXT_descriptor_indexing") {
					req.uses_descriptor_indexing = true;
				} else if (ext == "SPV_KHR_vulkan_memory_model") {
					req.uses_vulkan_memory_model = true;
				} else if (ext == "SPV_KHR_physical_storage_buffer" ||
						   ext == "SPV_EXT_physical_storage_buffer") {
					// Capabilities carry the exact device feature or subgroup-operation requirements.
				} else if (ext == "SPV_KHR_shader_ballot") {
					req.uses_legacy_subgroup_ballot = true;
				} else if (ext == "SPV_KHR_subgroup_vote") {
					req.uses_legacy_subgroup_vote = true;
				} else if (ext == "SPV_KHR_ray_query") {
					req.needs_ray_query = true;
				} else if (ext == "SPV_KHR_ray_cull_mask") {
					req.needs_ray_query = true;
					req.needs_ray_tracing_maintenance1 = true;
				} else if (ext == "SPV_KHR_ray_tracing_position_fetch") {
					req.needs_ray_query = true;
					req.needs_ray_query_position_fetch = true;
				} else if (ext == "SPV_KHR_untyped_pointers") {
					req.needs_shader_untyped_pointers = true;
				} else if (ext == "SPV_EXT_descriptor_heap") {
					req.needs_descriptor_heap				  = true;
					req.needs_storage_buffer_array_nonuniform = true;
					req.needs_shader_untyped_pointers		  = true;
				} else if (ext == "SPV_KHR_expect_assume") {
					req.needs_shader_expect_assume = true;
				} else if (ext == "SPV_KHR_float_controls2") {
					req.needs_shader_float_controls2 = true;
				} else if (ext == "SPV_KHR_compute_shader_derivatives" ||
						   ext == "SPV_NV_compute_shader_derivatives") {
					// The exact quads/linear requirement is represented by capabilities.
				} else if (ext == "SPV_KHR_maximal_reconvergence") {
					req.needs_shader_maximal_reconvergence = true;
				} else if (ext == "SPV_KHR_quad_control") {
					req.needs_shader_quad_control = true;
				} else if (ext == "SPV_KHR_subgroup_rotate") {
					// The exact rotate/clustered requirement is represented by capabilities.
				} else if (ext == "SPV_KHR_subgroup_uniform_control_flow") {
					req.needs_shader_subgroup_uniform_control_flow = true;
				} else if (ext == "SPV_KHR_workgroup_memory_explicit_layout") {
					req.needs_workgroup_memory_explicit_layout = true;
				} else if (ext == "SPV_KHR_zero_initialize_workgroup_memory") {
					req.needs_zero_initialize_workgroup_memory = true;
				} else if (ext == "SPV_KHR_variable_pointers") {
					req.needs_variable_pointers_storage_buffer = true;
				} else if (ext == "SPV_KHR_constant_data" || ext == "SPV_KHR_shader_constant_data") {
					req.needs_shader_constant_data = true;
				} else if (ext == "SPV_EXT_replicated_composites") {
					req.needs_shader_replicated_composites = true;
				} else if (ext == "SPV_KHR_relaxed_extended_instruction") {
					req.needs_shader_relaxed_extended_instruction = true;
				} else if (ext == "SPV_KHR_fma") {
					req.uses_shader_fma = true;
				} else if (ext == "SPV_KHR_abort") {
					req.needs_shader_abort = true;
				} else if (ext == "SPV_EXT_split_barrier") {
					req.needs_shader_split_barrier = true;
				} else if (ext == "SPV_EXT_shader_atomic_float_add") {
					req.uses_shader_atomic_float = true;
				} else if (ext == "SPV_EXT_shader_atomic_float16_add" ||
						   ext == "SPV_EXT_shader_atomic_float_min_max") {
					req.uses_shader_atomic_float2 = true;
				} else if (ext == "SPV_EXT_float8") {
					// Capabilities distinguish scalar float8 from cooperative-matrix support.
				} else if (ext == "SPV_NV_shader_atomic_fp16_vector") {
					req.needs_shader_float16_vector_atomics = true;
				} else if (ext == "SPV_EXT_shader_image_int64") {
					req.needs_shader_image_int64_atomics = true;
				} else {
					req.unhandled_extensions.insert(ext);
				}
			} else if (op == SpvOpSRem || op == SpvOpSMod) {
				req.uses_signed_remainder = true;
			} else if (uint16_t const operand = non_gather_image_operand_index(op); operand != 0) {
				if (wc > operand && (w[operand] & SpvImageOperandsOffsetMask)) {
					req.compute_extensions.maintenance8.maintenance8 = VK_TRUE;
				}
			} else if (op == SpvOpTypeVector && wc >= 4) {
				TypeInfo type;
				type.kind	  = TypeInfo::Kind::Vector;
				type.elem_type = w[2];
				types[w[1]]	  = std::move(type);
			} else if (op == SpvOpTypeInt && wc >= 4) {
				TypeInfo type;
				type.kind	  = TypeInfo::Kind::Int;
				type.bit_width = w[2];
				types[w[1]]	  = std::move(type);
			} else if (op == SpvOpTypeFloat && wc >= 3) {
				TypeInfo type;
				type.kind		= TypeInfo::Kind::Float;
				type.bit_width	= w[2];
				types[w[1]]		= std::move(type);
			} else if (op == SpvOpTypePointer && wc >= 4) {
				TypeInfo type;
				type.kind			= TypeInfo::Kind::Pointer;
				type.storage_class	= w[2];
				type.elem_type		= w[3];
				types[w[1]]			= std::move(type);
			} else if (op == SpvOpTypeStruct && wc >= 2) {
				TypeInfo type;
				type.kind = TypeInfo::Kind::Struct;
				type.member_types.assign(&w[2], &w[wc]);
				types[w[1]] = std::move(type);
			} else if (op == SpvOpTypeRuntimeArray && wc >= 3) {
				TypeInfo type;
				type.kind		= TypeInfo::Kind::RuntimeArray;
				type.elem_type	= w[2];
				types[w[1]]		= std::move(type);
			} else if (op == SpvOpDecorate && wc >= 3) {
				if (w[2] == SpvDecorationBlock) { block_structs.insert(w[1]); }
			} else if (op == SpvOpVariable && wc >= 4) {
				value_types[w[2]] = w[1];
				variables.push_back(VariableInfo{.pointer_type = w[1], .storage_class = w[3]});
			} else if ((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain || op == SpvOpPtrAccessChain ||
						op == SpvOpInBoundsPtrAccessChain || op == SpvOpImageTexelPointer ||
						op == SpvOpCopyObject || op == SpvOpPhi || op == SpvOpSelect || op == SpvOpLoad) &&
					   wc >= 3) {
				value_types[w[2]] = w[1];
			} else if (op == SpvOpFmaKHR && wc >= 3) {
				value_types[w[2]] = w[1];
				mark_shader_fma_width(w[1]);
			} else if (op == SpvOpAtomicFAddEXT && wc >= 4) {
				value_types[w[2]] = w[1];
				mark_atomic_float(w[1], w[3], true);
			} else if ((op == SpvOpAtomicFMinEXT || op == SpvOpAtomicFMaxEXT) && wc >= 4) {
				value_types[w[2]] = w[1];
				mark_atomic_float_min_max(w[1], w[3]);
			} else if ((op == SpvOpAtomicLoad || (op >= SpvOpAtomicExchange && op <= SpvOpAtomicXor)) &&
					   wc >= 4) {
				value_types[w[2]] = w[1];
				mark_atomic_float(w[1], w[3], false);
				mark_atomic_int64(w[1], w[3]);
			} else if (op == SpvOpAtomicStore && wc >= 5) {
				auto const value_type_it = value_types.find(w[4]);
				if (value_type_it != value_types.end()) {
					mark_atomic_float(value_type_it->second, w[1], false);
					mark_atomic_int64(value_type_it->second, w[1]);
				}
			} else if (op == SpvOpConstant && wc >= 4) {
				constants[w[2]] = w[3];
				value_types[w[2]] = w[1];
			} else if (op == SpvOpReadClockKHR && wc >= 4) {
				read_clock_scope_ids.push_back(w[3]);
				req.uses_shader_clock = true;
			}
			bool const is_group_nonuniform =
					(op >= SpvOpGroupNonUniformElect && op <= SpvOpGroupNonUniformQuadSwap) ||
					op == SpvOpGroupNonUniformRotateKHR || op == SpvOpGroupNonUniformQuadAllKHR ||
					op == SpvOpGroupNonUniformQuadAnyKHR || op == SpvOpGroupNonUniformPartitionEXT;
			if (is_group_nonuniform && wc >= 3) {
				if (type_is_subgroup_extended(w[1])) { req.needs_shader_subgroup_extended_types = true; }
				for (uint16_t operand = 3; operand < wc; ++operand) {
					auto const value_type_it = value_types.find(w[operand]);
					if (value_type_it != value_types.end() && type_is_subgroup_extended(value_type_it->second)) {
						req.needs_shader_subgroup_extended_types = true;
					}
				}
			}
			idx += wc;
		}
		if (req.needs_scalar_block_layout && req.needs_workgroup_memory_explicit_layout) {
			req.needs_workgroup_memory_explicit_layout_scalar = true;
		}

		for (const VariableInfo &variable: variables) {
			if (variable.storage_class != SpvStorageClassUniform) { continue; }
			auto const pointer_it = types.find(variable.pointer_type);
			if (pointer_it == types.end() || pointer_it->second.kind != TypeInfo::Kind::Pointer) { continue; }
			uint32_t const block_type_id = pointer_it->second.elem_type;
			if (!block_structs.contains(block_type_id)) { continue; }
			auto const block_it = types.find(block_type_id);
			if (block_it == types.end() || block_it->second.member_types.empty()) { continue; }
			auto const last_member_it = types.find(block_it->second.member_types.back());
			if (last_member_it != types.end() && last_member_it->second.kind == TypeInfo::Kind::RuntimeArray) {
				req.needs_shader_uniform_buffer_unsized_array = true;
			}
		}

		for (uint32_t const scope_id: read_clock_scope_ids) {
			auto it = constants.find(scope_id);
			if (it == constants.end()) { continue; }
			if (it->second == SpvScopeDevice) {
				req.needs_shader_device_clock = true;
			} else if (it->second == SpvScopeSubgroup) {
				req.needs_shader_subgroup_clock = true;
			}
		}

		if (req.uses_shader_clock && !req.needs_shader_device_clock && !req.needs_shader_subgroup_clock) {
			req.needs_shader_device_clock	= true;
			req.needs_shader_subgroup_clock = true;
		}

		return req;
	}

	uint32_t resolve_descriptor_count(const std::unordered_map<uint32_t, TypeInfo> &types,
									  const std::unordered_map<uint32_t, uint64_t> &constants, uint32_t &type_id) {
		uint32_t count = 1;
		while (true) {
			auto it = types.find(type_id);
			if (it == types.end()) { break; }
			const TypeInfo &t = it->second;
			if (t.kind == TypeInfo::Kind::Array) {
				auto c_it = constants.find(t.length_id);
				count	  = c_it == constants.end() ? 1 : static_cast<uint32_t>(c_it->second);
				type_id	  = t.elem_type;
				continue;
			}
			if (t.kind == TypeInfo::Kind::RuntimeArray) {
				count	= 1;
				type_id = t.elem_type;
				continue;
			}
			break;
		}
		return count == 0 ? 1 : count;
	}

	std::vector<ReflectedBinding> reflect_descriptor_bindings(const std::vector<uint32_t> &spirv) {
		if (spirv.size() < 5) { return {}; }


		std::unordered_map<uint32_t, TypeInfo> types;
		std::unordered_map<uint32_t, uint64_t> constants;
		std::unordered_map<uint32_t, uint32_t> binding_decoration;
		std::unordered_map<uint32_t, uint32_t> set_decoration;
		std::set<uint32_t>					   block_structs;
		std::set<uint32_t>					   buffer_block_structs;
		struct VarInfo {
			uint32_t pointer_type  = 0;
			uint32_t storage_class = 0;
		};
		std::unordered_map<uint32_t, VarInfo> variables;

		size_t idx = 5;
		while (idx < spirv.size()) {
			uint32_t const word0 = spirv[idx];
			auto const	   wc	 = uint16_t(word0 >> 16);
			auto const	   op	 = uint16_t(word0 & 0xFFFFU);
			if (wc == 0 || idx + wc > spirv.size()) { break; }
			const uint32_t *w = &spirv[idx];
			switch (op) {
				case SpvOpDecorate:
					if (wc >= 3) {
						uint32_t const target = w[1];
						uint32_t const deco	  = w[2];
						if (deco == SpvDecorationBinding && wc >= 4) {
							binding_decoration[target] = w[3];
						} else if (deco == SpvDecorationDescriptorSet && wc >= 4) {
							set_decoration[target] = w[3];
						} else if (deco == SpvDecorationBlock) {
							block_structs.insert(target);
						} else if (deco == SpvDecorationBufferBlock) {
							buffer_block_structs.insert(target);
						}
					}
					break;
				case SpvOpTypePointer:
					if (wc >= 4) {
						TypeInfo t;
						t.kind			= TypeInfo::Kind::Pointer;
						t.storage_class = w[2];
						t.elem_type		= w[3];
						types[w[1]]		= t;
					}
					break;
				case SpvOpTypeStruct:
					if (wc >= 2) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::Struct;
						types[w[1]] = t;
					}
					break;
				case SpvOpTypeArray:
					if (wc >= 4) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::Array;
						t.elem_type = w[2];
						t.length_id = w[3];
						types[w[1]] = t;
					}
					break;
				case SpvOpTypeRuntimeArray:
					if (wc >= 3) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::RuntimeArray;
						t.elem_type = w[2];
						types[w[1]] = t;
					}
					break;
				case SpvOpTypeSampler:
					if (wc >= 2) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::Sampler;
						types[w[1]] = t;
					}
					break;
				case SpvOpTypeImage:
					if (wc >= 8) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::Image;
						t.sampled	= w[7];
						types[w[1]] = t;
					}
					break;
				case SpvOpTypeSampledImage:
					if (wc >= 3) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::SampledImage;
						t.elem_type = w[2];
						types[w[1]] = t;
					}
					break;
				case SpvOpTypeAccelerationStructureKHR:
					if (wc >= 2) {
						TypeInfo t;
						t.kind		= TypeInfo::Kind::AccelStruct;
						types[w[1]] = t;
					}
					break;
				case SpvOpConstant:
					if (wc >= 4) { constants[w[2]] = w[3]; }
					break;
				case SpvOpVariable:
					if (wc >= 4) { variables[w[2]] = VarInfo{.pointer_type = w[1], .storage_class = w[3]}; }
					break;
				default:
					break;
			}
			idx += wc;
		}

		std::vector<ReflectedBinding> out;
		for (const auto &[var_id, var]: variables) {
			auto b_it = binding_decoration.find(var_id);
			auto s_it = set_decoration.find(var_id);
			if (b_it == binding_decoration.end() || s_it == set_decoration.end()) { continue; }
			auto p_it = types.find(var.pointer_type);
			if (p_it == types.end() || p_it->second.kind != TypeInfo::Kind::Pointer) { continue; }

			uint32_t	   base_type		= p_it->second.elem_type;
			uint32_t const descriptor_count = resolve_descriptor_count(types, constants, base_type);
			auto		   t_it				= types.find(base_type);
			if (t_it == types.end()) { continue; }

			VkDescriptorType desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			if (var.storage_class == SpvStorageClassStorageBuffer) {
				desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			} else if (var.storage_class == SpvStorageClassUniform) {
				if (buffer_block_structs.contains(base_type)) {
					desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
				} else if (block_structs.contains(base_type)) {
					desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
				} else {
					continue;
				}
			} else if (var.storage_class == SpvStorageClassUniformConstant) {
				if (t_it->second.kind == TypeInfo::Kind::Sampler) {
					desc_type = VK_DESCRIPTOR_TYPE_SAMPLER;
				} else if (t_it->second.kind == TypeInfo::Kind::SampledImage) {
					desc_type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
				} else if (t_it->second.kind == TypeInfo::Kind::Image) {
					desc_type = t_it->second.sampled == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
														  : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
				} else if (t_it->second.kind == TypeInfo::Kind::AccelStruct) {
					desc_type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
				} else {
					continue;
				}
			} else {
				continue;
			}

			out.push_back(ReflectedBinding{
					.set	 = s_it->second,
					.binding = b_it->second,
					.type	 = desc_type,
					.count	 = descriptor_count,
			});
		}

		return out;
	}

} // namespace

RuntimeResult run_device_info_dump(const RuntimeConfig &config, std::string &out_text) {
	std::string out;

	VkApplicationInfo const app_info = {
			.sType				= VK_STRUCTURE_TYPE_APPLICATION_INFO,
			.pNext				= nullptr,
			.pApplicationName	= "shader_explorer",
			.applicationVersion = 1,
			.pEngineName		= "shader_explorer engine",
			.engineVersion		= 1,
			.apiVersion			= VK_API_VERSION_1_4,
	};

	InstanceScope			   scope;
	VkInstanceCreateInfo const instance_ci = {
			.sType					 = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
			.pNext					 = nullptr,
			.flags					 = 0,
			.pApplicationInfo		 = &app_info,
			.enabledLayerCount		 = 0,
			.ppEnabledLayerNames	 = nullptr,
			.enabledExtensionCount	 = 0,
			.ppEnabledExtensionNames = nullptr,
	};
	if (vkCreateInstance(&instance_ci, nullptr, &scope.instance) != VK_SUCCESS) {
		return runtime_fail(RuntimeFailure::VkCreateInstanceFailed);
	}

	uint32_t	   device_count		= 0;
	VkResult const enumerate_result = vkEnumeratePhysicalDevices(scope.instance, &device_count, nullptr);
	if (enumerate_result != VK_SUCCESS) { return runtime_fail(RuntimeFailure::VkEnumeratePhysicalDevicesFailed); }
	if (device_count == 0) {
		std::string detail = "device_count=0";
		if (!config.gpu_key.empty()) {
			detail += ", gpu_preset=";
			detail += config.gpu_key;
		}
		return runtime_fail(RuntimeFailure::NoPhysicalDevice, detail);
	}

	std::vector<VkPhysicalDevice> devices(device_count);
	vkEnumeratePhysicalDevices(scope.instance, &device_count, devices.data());
	VkPhysicalDevice physical_device = devices[0];

	VkPhysicalDeviceSubgroupProperties subgroup_props{};
	subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
	subgroup_props.pNext = nullptr;
	VkPhysicalDeviceProperties2 props2{};
	props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
	props2.pNext = &subgroup_props;
	vkGetPhysicalDeviceProperties2(physical_device, &props2);

	const VkPhysicalDeviceProperties &props = props2.properties;

	out += fmt::format("device.name={}\n", props.deviceName);
	out += fmt::format("device.vendor_id={}\n", props.vendorID);
	out += fmt::format("device.device_id={}\n", props.deviceID);
	out += fmt::format("device.api_version={}.{}.{}\n", VK_API_VERSION_MAJOR(props.apiVersion),
					   VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion));
	uint32_t advertised_extension_count = 0;
	if (vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &advertised_extension_count, nullptr) ==
		VK_SUCCESS) {
		std::vector<VkExtensionProperties> advertised_extensions(advertised_extension_count);
		if (vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &advertised_extension_count,
										 advertised_extensions.data()) == VK_SUCCESS) {
			std::ranges::sort(advertised_extensions,
					  [](const VkExtensionProperties &a, const VkExtensionProperties &b) {
						  return std::strcmp(a.extensionName, b.extensionName) < 0;
					  });
			out += fmt::format("advertised_extension_count={}\n", advertised_extension_count);
			for (const auto &extension: advertised_extensions) {
				out += fmt::format("advertised_extension.{}={}\n", extension.extensionName, extension.specVersion);
			}
		}
	}
	out += fmt::format("limits.max_compute_shared_memory_size={}\n", props.limits.maxComputeSharedMemorySize);
	out += fmt::format("limits.max_compute_work_group_invocations={}\n", props.limits.maxComputeWorkGroupInvocations);
	out += fmt::format("limits.max_compute_work_group_size={},{},{}\n", props.limits.maxComputeWorkGroupSize[0],
					   props.limits.maxComputeWorkGroupSize[1], props.limits.maxComputeWorkGroupSize[2]);
	out += fmt::format("subgroup.size={}\n", subgroup_props.subgroupSize);
	out += fmt::format("subgroup.supported_stages=0x{:x}\n", subgroup_props.supportedStages);
	out += fmt::format("subgroup.supported_operations=0x{:x}\n", subgroup_props.supportedOperations);
	out += fmt::format("subgroup.compute_stage_supported={}\n",
					   (subgroup_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U ? "true" : "false");
	auto append_subgroup_operation = [&](std::string_view name, VkSubgroupFeatureFlagBits operation) {
		out += fmt::format("subgroup.operation.{}={}\n", name,
						   (subgroup_props.supportedOperations & operation) != 0U ? "true" : "false");
	};
	append_subgroup_operation("basic", VK_SUBGROUP_FEATURE_BASIC_BIT);
	append_subgroup_operation("vote", VK_SUBGROUP_FEATURE_VOTE_BIT);
	append_subgroup_operation("arithmetic", VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
	append_subgroup_operation("ballot", VK_SUBGROUP_FEATURE_BALLOT_BIT);
	append_subgroup_operation("shuffle", VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
	append_subgroup_operation("shuffle_relative", VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT);
	append_subgroup_operation("clustered", VK_SUBGROUP_FEATURE_CLUSTERED_BIT);
	append_subgroup_operation("quad", VK_SUBGROUP_FEATURE_QUAD_BIT);
	append_subgroup_operation("partitioned", VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV);
	append_subgroup_operation("rotate", VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR);
	append_subgroup_operation("rotate_clustered", VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR);
	out += fmt::format("subgroup.supports_arithmetic={}\n",
					   ((subgroup_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0U) ? "true"
																										 : "false");
	out += fmt::format("subgroup.quad_operations_in_all_stages={}\n",
					   subgroup_props.quadOperationsInAllStages == VK_TRUE ? "true" : "false");

	VkPhysicalDeviceRayQueryFeaturesKHR ray_query_features = {
			.sType	  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
			.pNext	  = nullptr,
			.rayQuery = VK_FALSE,
	};
	VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR ray_tracing_maintenance1_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
			.pNext = &ray_query_features,
			.rayTracingMaintenance1 = VK_FALSE,
			.rayTracingPipelineTraceRaysIndirect2 = VK_FALSE,
	};
	VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR ray_tracing_position_fetch_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
			.pNext = &ray_tracing_maintenance1_features,
			.rayTracingPositionFetch = VK_FALSE,
	};
	VkPhysicalDeviceShaderFloat8FeaturesEXT shader_float8_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
			.pNext = &ray_tracing_position_fetch_features,
			.shaderFloat8 = VK_FALSE,
			.shaderFloat8CooperativeMatrix = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic_float2_features{};
	atomic_float2_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
	atomic_float2_features.pNext = &shader_float8_features;
	VkPhysicalDeviceShaderUniformBufferUnsizedArrayFeaturesEXT uniform_buffer_unsized_array_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_FEATURES_EXT,
			.pNext = &atomic_float2_features,
			.shaderUniformBufferUnsizedArray = VK_FALSE,
	};
	VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
			.pNext = &uniform_buffer_unsized_array_features,
			.shaderImageInt64Atomics = VK_FALSE,
			.sparseImageInt64Atomics = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloat16VectorFeaturesNV atomic_float16_vector_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT16_VECTOR_FEATURES_NV,
			.pNext = &image_atomic_int64_features,
			.shaderFloat16VectorAtomics = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_features{};
	atomic_float_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
	atomic_float_features.pNext = &atomic_float16_vector_features;
	VkPhysicalDeviceShaderSplitBarrierFeaturesEXT split_barrier_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_FEATURES_EXT,
			.pNext = &atomic_float_features,
			.shaderSplitBarrier = VK_FALSE,
	};
	VkPhysicalDeviceShaderAbortFeaturesKHR shader_abort_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ABORT_FEATURES_KHR,
			.pNext = &split_barrier_features,
			.shaderAbort = VK_FALSE,
	};
	VkPhysicalDeviceShaderFmaFeaturesKHR shader_fma_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR,
			.pNext = &shader_abort_features,
			.shaderFmaFloat16 = VK_FALSE,
			.shaderFmaFloat32 = VK_FALSE,
			.shaderFmaFloat64 = VK_FALSE,
	};
	VkPhysicalDeviceShaderConstantDataFeaturesKHR shader_constant_data_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CONSTANT_DATA_FEATURES_KHR,
			.pNext = &shader_fma_features,
			.shaderConstantData = VK_FALSE,
	};
	VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR workgroup_memory_explicit_layout_features{};
	workgroup_memory_explicit_layout_features.sType =
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
	workgroup_memory_explicit_layout_features.pNext = &shader_constant_data_features;
	VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR subgroup_uniform_control_flow_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR,
			.pNext = &workgroup_memory_explicit_layout_features,
			.shaderSubgroupUniformControlFlow = VK_FALSE,
	};
	VkPhysicalDeviceShaderQuadControlFeaturesKHR quad_control_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR,
			.pNext = &subgroup_uniform_control_flow_features,
			.shaderQuadControl = VK_FALSE,
	};
	VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maximal_reconvergence_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
			.pNext = &quad_control_features,
			.shaderMaximalReconvergence = VK_FALSE,
	};
	VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR compute_derivatives_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
			.pNext = &maximal_reconvergence_features,
			.computeDerivativeGroupQuads = VK_FALSE,
			.computeDerivativeGroupLinear = VK_FALSE,
	};
	VkPhysicalDeviceAccelerationStructureFeaturesKHR accel_struct_features = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
			.pNext								= &compute_derivatives_features,
			.accelerationStructure				= VK_FALSE,
			.accelerationStructureCaptureReplay = VK_FALSE,
			.accelerationStructureIndirectBuild = VK_FALSE,
			.accelerationStructureHostCommands	= VK_FALSE,
			.descriptorBindingAccelerationStructureUpdateAfterBind = VK_FALSE,
	};
	VkPhysicalDeviceShaderIntegerDotProductFeatures integer_dot_product_features = {
			.sType					 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
			.pNext					 = &accel_struct_features,
			.shaderIntegerDotProduct = VK_FALSE,
	};
	VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat16_features = {
			.sType							 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
			.pNext							 = &integer_dot_product_features,
			.shaderBFloat16Type				 = VK_FALSE,
			.shaderBFloat16DotProduct		 = VK_FALSE,
			.shaderBFloat16CooperativeMatrix = VK_FALSE,
	};
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative_matrix_features = {
			.sType								 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
			.pNext								 = &bfloat16_features,
			.cooperativeMatrix					 = VK_FALSE,
			.cooperativeMatrixRobustBufferAccess = VK_FALSE,
	};
	VkPhysicalDeviceShaderClockFeaturesKHR shader_clock_features = {
			.sType				 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
			.pNext				 = &cooperative_matrix_features,
			.shaderSubgroupClock = VK_FALSE,
			.shaderDeviceClock	 = VK_FALSE,
	};
	VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untyped_ptr_features = {
			.sType				   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
			.pNext				   = &shader_clock_features,
			.shaderUntypedPointers = VK_FALSE,
	};
	VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap_features{};
	descriptor_heap_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT;
	descriptor_heap_features.pNext = &untyped_ptr_features;
	VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_buffer_features = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
			.pNext								= &descriptor_heap_features,
			.descriptorBuffer					= VK_FALSE,
			.descriptorBufferCaptureReplay		= VK_FALSE,
			.descriptorBufferImageLayoutIgnored = VK_FALSE,
			.descriptorBufferPushDescriptors	= VK_FALSE,
	};
	VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_size_control = {
			.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
			.pNext				  = &descriptor_buffer_features,
			.subgroupSizeControl  = VK_FALSE,
			.computeFullSubgroups = VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupRotateFeatures subgroup_rotate_features = {
			.sType						   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES,
			.pNext						   = &subgroup_size_control,
			.shaderSubgroupRotate		   = VK_FALSE,
			.shaderSubgroupRotateClustered = VK_FALSE,
	};
	VkPhysicalDeviceShaderFloatControls2Features shader_float_controls2_features = {
			.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES,
			.pNext				  = &subgroup_rotate_features,
			.shaderFloatControls2 = VK_FALSE,
	};
	VkPhysicalDeviceShaderExpectAssumeFeatures shader_expect_assume_features = {
			.sType				= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES,
			.pNext				= &shader_float_controls2_features,
			.shaderExpectAssume = VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures shader_subgroup_extended_types_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
			.pNext = &shader_expect_assume_features,
			.shaderSubgroupExtendedTypes = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicInt64Features shader_atomic_int64_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
			.pNext = &shader_subgroup_extended_types_features,
			.shaderBufferInt64Atomics = VK_FALSE,
			.shaderSharedInt64Atomics = VK_FALSE,
	};
	VkPhysicalDeviceVulkan14Features vk14 = {
			.sType									= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
			.pNext									= &shader_atomic_int64_features,
			.globalPriorityQuery					= VK_FALSE,
			.shaderSubgroupRotate					= VK_FALSE,
			.shaderSubgroupRotateClustered			= VK_FALSE,
			.shaderFloatControls2					= VK_FALSE,
			.shaderExpectAssume						= VK_FALSE,
			.rectangularLines						= VK_FALSE,
			.bresenhamLines							= VK_FALSE,
			.smoothLines							= VK_FALSE,
			.stippledRectangularLines				= VK_FALSE,
			.stippledBresenhamLines					= VK_FALSE,
			.stippledSmoothLines					= VK_FALSE,
			.vertexAttributeInstanceRateDivisor		= VK_FALSE,
			.vertexAttributeInstanceRateZeroDivisor = VK_FALSE,
			.indexTypeUint8							= VK_FALSE,
			.dynamicRenderingLocalRead				= VK_FALSE,
			.maintenance5							= VK_FALSE,
			.maintenance6							= VK_FALSE,
			.pipelineProtectedAccess				= VK_FALSE,
			.pipelineRobustness						= VK_FALSE,
			.hostImageCopy							= VK_FALSE,
			.pushDescriptor							= VK_FALSE,
	};
	VkPhysicalDeviceVulkan13Features vk13 = {
			.sType												= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
			.pNext												= &vk14,
			.robustImageAccess									= VK_FALSE,
			.inlineUniformBlock									= VK_FALSE,
			.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_FALSE,
			.pipelineCreationCacheControl						= VK_FALSE,
			.privateData										= VK_FALSE,
			.shaderDemoteToHelperInvocation						= VK_FALSE,
			.shaderTerminateInvocation							= VK_FALSE,
			.subgroupSizeControl								= VK_FALSE,
			.computeFullSubgroups								= VK_FALSE,
			.synchronization2									= VK_FALSE,
			.textureCompressionASTC_HDR							= VK_FALSE,
			.shaderZeroInitializeWorkgroupMemory				= VK_FALSE,
			.dynamicRendering									= VK_FALSE,
			.shaderIntegerDotProduct							= VK_FALSE,
			.maintenance4										= VK_FALSE,
	};
	VkPhysicalDeviceVulkan12Features vk12{};
	vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	vk12.pNext = &vk13;
	VkPhysicalDeviceVulkan11Features vk11{};
	vk11.sType						= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
	vk11.pNext						= &vk12;
	VkPhysicalDeviceFeatures2 feat2 = {
			.sType	  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
			.pNext	  = &vk11,
			.features = {},
	};
	ComputeExtensionFeatures compute_features;
	compute_features.prepend(feat2.pNext, true);
	vkGetPhysicalDeviceFeatures2(physical_device, &feat2);
	out += fmt::format("feature.shader_image_gather_extended={}\n", feat2.features.shaderImageGatherExtended == VK_TRUE);
	for (const char *name: {VK_ARM_SHADER_CORE_BUILTINS_EXTENSION_NAME,
						   VK_INTEL_SHADER_INTEGER_FUNCTIONS_2_EXTENSION_NAME,
						   VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME,
						   VK_KHR_MAINTENANCE_8_EXTENSION_NAME}) {
		out += fmt::format("extension.{}={}\n", name, device_supports_extension(physical_device, name));
	}
	out += fmt::format("feature.shader_core_builtins={}\n"
					   "feature.shader_integer_functions2={}\n"
					   "feature.cooperative_matrix_properties2={}\n"
					   "feature.cooperative_matrix_conversions={}\n"
					   "feature.cooperative_matrix_reductions={}\n"
					   "feature.cooperative_matrix_per_element_operations={}\n"
					   "feature.cooperative_matrix_get_coordinate={}\n"
					   "feature.maintenance8={}\n",
					   compute_features.core_builtins.shaderCoreBuiltins == VK_TRUE,
					   compute_features.integer_functions.shaderIntegerFunctions2 == VK_TRUE,
					   compute_features.matrix.cooperativeMatrixProperties2 == VK_TRUE,
					   compute_features.matrix.cooperativeMatrixConversions == VK_TRUE,
					   compute_features.matrix.cooperativeMatrixReductions == VK_TRUE,
					   compute_features.matrix.cooperativeMatrixPerElementOperations == VK_TRUE,
					   compute_features.matrix.cooperativeMatrixGetCoordinate == VK_TRUE,
					   compute_features.maintenance8.maintenance8 == VK_TRUE);
	bool const has_vulkan_1_2 = props.apiVersion >= VK_API_VERSION_1_2;
	bool const has_vulkan_1_4 = props.apiVersion >= VK_API_VERSION_1_4;

	VkPhysicalDeviceFloatControlsProperties float_controls_props{};
	float_controls_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
	float_controls_props.pNext = nullptr;
	VkPhysicalDeviceSubgroupSizeControlProperties subgroup_size_props{};
	subgroup_size_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
	subgroup_size_props.pNext = &float_controls_props;
	VkPhysicalDeviceProperties2 props_ext2{};
	props_ext2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
	props_ext2.pNext = &subgroup_size_props;
	vkGetPhysicalDeviceProperties2(physical_device, &props_ext2);
	auto append_float_controls = [&](std::string_view mode, VkBool32 f16, VkBool32 f32, VkBool32 f64) {
		out += fmt::format("float_controls.{}.float16={}\n", mode, f16 == VK_TRUE ? "true" : "false");
		out += fmt::format("float_controls.{}.float32={}\n", mode, f32 == VK_TRUE ? "true" : "false");
		out += fmt::format("float_controls.{}.float64={}\n", mode, f64 == VK_TRUE ? "true" : "false");
	};
	append_float_controls("denorm_preserve", float_controls_props.shaderDenormPreserveFloat16,
					  float_controls_props.shaderDenormPreserveFloat32,
					  float_controls_props.shaderDenormPreserveFloat64);
	append_float_controls("denorm_flush_to_zero", float_controls_props.shaderDenormFlushToZeroFloat16,
					  float_controls_props.shaderDenormFlushToZeroFloat32,
					  float_controls_props.shaderDenormFlushToZeroFloat64);
	append_float_controls("signed_zero_inf_nan_preserve",
					  float_controls_props.shaderSignedZeroInfNanPreserveFloat16,
					  float_controls_props.shaderSignedZeroInfNanPreserveFloat32,
					  float_controls_props.shaderSignedZeroInfNanPreserveFloat64);
	append_float_controls("rounding_mode_rte", float_controls_props.shaderRoundingModeRTEFloat16,
					  float_controls_props.shaderRoundingModeRTEFloat32,
					  float_controls_props.shaderRoundingModeRTEFloat64);
	append_float_controls("rounding_mode_rtz", float_controls_props.shaderRoundingModeRTZFloat16,
					  float_controls_props.shaderRoundingModeRTZFloat32,
					  float_controls_props.shaderRoundingModeRTZFloat64);

	out += fmt::format("feature.shader_int64={}\n", feat2.features.shaderInt64 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_int64_atomics={}\n",
					   (has_vulkan_1_2 ? vk12.shaderBufferInt64Atomics
									 : shader_atomic_int64_features.shaderBufferInt64Atomics) == VK_TRUE
						   ? "true"
						   : "false");
	out += fmt::format("feature.shader_shared_int64_atomics={}\n",
					   (has_vulkan_1_2 ? vk12.shaderSharedInt64Atomics
									 : shader_atomic_int64_features.shaderSharedInt64Atomics) == VK_TRUE
						   ? "true"
						   : "false");
	out += fmt::format("feature.shader_int16={}\n", feat2.features.shaderInt16 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_float64={}\n", feat2.features.shaderFloat64 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.storage_buffer_16bit_access={}\n",
					   vk11.storageBuffer16BitAccess == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.uniform_and_storage_buffer_16bit_access={}\n",
					   vk11.uniformAndStorageBuffer16BitAccess == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.storage_push_constant_16={}\n",
					   vk11.storagePushConstant16 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_int8={}\n", vk12.shaderInt8 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_float16={}\n", vk12.shaderFloat16 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_float_controls2={}\n",
					   (has_vulkan_1_4 ? vk14.shaderFloatControls2
									   : shader_float_controls2_features.shaderFloatControls2) == VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.shader_expect_assume={}\n",
					   (has_vulkan_1_4 ? vk14.shaderExpectAssume : shader_expect_assume_features.shaderExpectAssume) ==
									   VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.storage_buffer_8bit_access={}\n",
					   vk12.storageBuffer8BitAccess == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.uniform_and_storage_buffer_8bit_access={}\n",
					   vk12.uniformAndStorageBuffer8BitAccess == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.storage_push_constant_8={}\n", vk12.storagePushConstant8 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.runtime_descriptor_array={}\n",
					   vk12.runtimeDescriptorArray == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.scalar_block_layout={}\n", vk12.scalarBlockLayout == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.vulkan_memory_model={}\n", vk12.vulkanMemoryModel == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.vulkan_memory_model_device_scope={}\n",
					   vk12.vulkanMemoryModelDeviceScope == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_uniform_buffer_array_nonuniform_indexing={}\n",
					   vk12.shaderUniformBufferArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_sampled_image_array_nonuniform_indexing={}\n",
					   vk12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_storage_buffer_array_nonuniform_indexing={}\n",
					   vk12.shaderStorageBufferArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_storage_image_array_nonuniform_indexing={}\n",
					   vk12.shaderStorageImageArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_input_attachment_array_nonuniform_indexing={}\n",
					   vk12.shaderInputAttachmentArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_uniform_texel_buffer_array_dynamic_indexing={}\n",
					   vk12.shaderUniformTexelBufferArrayDynamicIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_storage_texel_buffer_array_dynamic_indexing={}\n",
					   vk12.shaderStorageTexelBufferArrayDynamicIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_uniform_texel_buffer_array_nonuniform_indexing={}\n",
					   vk12.shaderUniformTexelBufferArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_storage_texel_buffer_array_nonuniform_indexing={}\n",
					   vk12.shaderStorageTexelBufferArrayNonUniformIndexing == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.buffer_device_address={}\n", vk12.bufferDeviceAddress == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_untyped_pointers={}\n",
					   untyped_ptr_features.shaderUntypedPointers == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_device_clock={}\n",
					   shader_clock_features.shaderDeviceClock == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_subgroup_clock={}\n",
					   shader_clock_features.shaderSubgroupClock == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_subgroup_rotate={}\n",
					   (has_vulkan_1_4 ? vk14.shaderSubgroupRotate : subgroup_rotate_features.shaderSubgroupRotate) ==
									   VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.shader_subgroup_rotate_clustered={}\n",
					   (has_vulkan_1_4 ? vk14.shaderSubgroupRotateClustered
									   : subgroup_rotate_features.shaderSubgroupRotateClustered) == VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.cooperative_matrix={}\n",
					   cooperative_matrix_features.cooperativeMatrix == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_bfloat16_type={}\n",
					   bfloat16_features.shaderBFloat16Type == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_bfloat16_dot_product={}\n",
					   bfloat16_features.shaderBFloat16DotProduct == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_bfloat16_cooperative_matrix={}\n",
					   bfloat16_features.shaderBFloat16CooperativeMatrix == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_integer_dot_product={}\n",
					   integer_dot_product_features.shaderIntegerDotProduct == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.acceleration_structure={}\n",
					   accel_struct_features.accelerationStructure == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.ray_query={}\n", ray_query_features.rayQuery == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.ray_tracing_maintenance1={}\n",
					   ray_tracing_maintenance1_features.rayTracingMaintenance1 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.ray_tracing_position_fetch={}\n",
					   ray_tracing_position_fetch_features.rayTracingPositionFetch == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_float8={}\n",
					   shader_float8_features.shaderFloat8 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_float8_cooperative_matrix={}\n",
					   shader_float8_features.shaderFloat8CooperativeMatrix == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.compute_derivative_group_quads={}\n",
					   compute_derivatives_features.computeDerivativeGroupQuads == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.compute_derivative_group_linear={}\n",
					   compute_derivatives_features.computeDerivativeGroupLinear == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_maximal_reconvergence={}\n",
					   maximal_reconvergence_features.shaderMaximalReconvergence == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_quad_control={}\n",
					   quad_control_features.shaderQuadControl == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_subgroup_uniform_control_flow={}\n",
					   subgroup_uniform_control_flow_features.shaderSubgroupUniformControlFlow == VK_TRUE ? "true"
																										 : "false");
	out += fmt::format("feature.workgroup_memory_explicit_layout={}\n",
					   workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayout == VK_TRUE ? "true"
																										 : "false");
	out += fmt::format("feature.workgroup_memory_explicit_layout_scalar_block_layout={}\n",
					   workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayoutScalarBlockLayout ==
									   VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.workgroup_memory_explicit_layout_8bit_access={}\n",
					   workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayout8BitAccess == VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.workgroup_memory_explicit_layout_16bit_access={}\n",
					   workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayout16BitAccess == VK_TRUE
							   ? "true"
							   : "false");
	out += fmt::format("feature.shader_constant_data={}\n",
					   shader_constant_data_features.shaderConstantData == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_fma_float16={}\n",
					   shader_fma_features.shaderFmaFloat16 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_fma_float32={}\n",
					   shader_fma_features.shaderFmaFloat32 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_fma_float64={}\n",
					   shader_fma_features.shaderFmaFloat64 == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_abort={}\n", shader_abort_features.shaderAbort == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_split_barrier={}\n",
					   split_barrier_features.shaderSplitBarrier == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float32_atomics={}\n",
					   atomic_float_features.shaderBufferFloat32Atomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float32_atomic_add={}\n",
					   atomic_float_features.shaderBufferFloat32AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float16_atomic_add={}\n",
					   atomic_float2_features.shaderBufferFloat16AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float16_atomic_add={}\n",
					   atomic_float2_features.shaderSharedFloat16AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float16_atomic_min_max={}\n",
					   atomic_float2_features.shaderBufferFloat16AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float32_atomic_min_max={}\n",
					   atomic_float2_features.shaderBufferFloat32AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float64_atomic_min_max={}\n",
					   atomic_float2_features.shaderBufferFloat64AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float16_atomic_min_max={}\n",
					   atomic_float2_features.shaderSharedFloat16AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float32_atomic_min_max={}\n",
					   atomic_float2_features.shaderSharedFloat32AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float64_atomic_min_max={}\n",
					   atomic_float2_features.shaderSharedFloat64AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_image_float32_atomic_min_max={}\n",
					   atomic_float2_features.shaderImageFloat32AtomicMinMax == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float64_atomics={}\n",
					   atomic_float_features.shaderBufferFloat64Atomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_buffer_float64_atomic_add={}\n",
					   atomic_float_features.shaderBufferFloat64AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float32_atomics={}\n",
					   atomic_float_features.shaderSharedFloat32Atomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float32_atomic_add={}\n",
					   atomic_float_features.shaderSharedFloat32AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float64_atomics={}\n",
					   atomic_float_features.shaderSharedFloat64Atomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_shared_float64_atomic_add={}\n",
					   atomic_float_features.shaderSharedFloat64AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_image_float32_atomics={}\n",
					   atomic_float_features.shaderImageFloat32Atomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_image_float32_atomic_add={}\n",
					   atomic_float_features.shaderImageFloat32AtomicAdd == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_float16_vector_atomics={}\n",
					   atomic_float16_vector_features.shaderFloat16VectorAtomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_image_int64_atomics={}\n",
					   image_atomic_int64_features.shaderImageInt64Atomics == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.shader_uniform_buffer_unsized_array={}\n",
					   uniform_buffer_unsized_array_features.shaderUniformBufferUnsizedArray == VK_TRUE ? "true"
																									  : "false");
	out += fmt::format("feature.descriptor_buffer={}\n",
					   descriptor_buffer_features.descriptorBuffer == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.descriptor_heap={}\n",
					   descriptor_heap_features.descriptorHeap == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.descriptor_heap_capture_replay={}\n",
					   descriptor_heap_features.descriptorHeapCaptureReplay == VK_TRUE ? "true" : "false");
	bool const push_descriptor_supported =
			has_vulkan_1_4 || device_supports_extension(physical_device, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
	out += fmt::format("feature.push_descriptor={}\n", push_descriptor_supported ? "true" : "false");
	out += fmt::format("feature.shader_subgroup_extended_types={}\n",
					   vk12.shaderSubgroupExtendedTypes == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.subgroup_size_control={}\n",
					   subgroup_size_control.subgroupSizeControl == VK_TRUE ? "true" : "false");
	out += fmt::format("feature.compute_full_subgroups={}\n",
					   subgroup_size_control.computeFullSubgroups == VK_TRUE ? "true" : "false");
	out += fmt::format("subgroup_size_control.min={}\n", subgroup_size_props.minSubgroupSize);
	out += fmt::format("subgroup_size_control.max={}\n", subgroup_size_props.maxSubgroupSize);
	out += fmt::format("subgroup_size_control.required_stages=0x{:x}\n",
					   subgroup_size_props.requiredSubgroupSizeStages);
	bool const required_compute_subgroup_size_supported =
			subgroup_size_control.subgroupSizeControl == VK_TRUE &&
			(subgroup_size_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U;
	out += fmt::format("subgroup_size_control.compute_stage_supported={}\n",
					   required_compute_subgroup_size_supported ? "true" : "false");
	out += "subgroup_size_control.valid_compute_sizes=";
	if (required_compute_subgroup_size_supported) {
		bool first = true;
		for (uint32_t size = subgroup_size_props.minSubgroupSize;
			 size != 0U && size <= subgroup_size_props.maxSubgroupSize;) {
			if (!first) { out += ','; }
			out += fmt::format("{}", size);
			first = false;
			if (size > subgroup_size_props.maxSubgroupSize / 2U) { break; }
			size *= 2U;
		}
	} else {
		out += "not-supported";
	}
	out += '\n';

	auto append_extension = [&](const char *name) {
		out += fmt::format("extension.{}={}\n", name,
						   device_supports_extension(physical_device, name) ? "true" : "false");
	};
	append_extension(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME);
	append_extension(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
	append_extension(VK_KHR_ZERO_INITIALIZE_WORKGROUP_MEMORY_EXTENSION_NAME);
	append_extension(VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME);
	append_extension(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_CONSTANT_DATA_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_RELAXED_EXTENDED_INSTRUCTION_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_FMA_EXTENSION_NAME);
	append_extension(VK_KHR_DEVICE_FAULT_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_ABORT_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_SPLIT_BARRIER_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
	append_extension(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME);
	append_extension(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
	append_extension(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
	append_extension(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
	append_extension(VK_NV_SHADER_ATOMIC_FLOAT16_VECTOR_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_SUBGROUP_BALLOT_EXTENSION_NAME);
	append_extension(VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME);

	out += fmt::format("extension.VK_KHR_push_descriptor={}\n",
					   device_supports_extension(physical_device, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ? "true"
																										 : "false");
	out += fmt::format("extension.VK_EXT_descriptor_buffer={}\n",
					   device_supports_extension(physical_device, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) ? "true"
																										   : "false");
	out += fmt::format("extension.VK_EXT_descriptor_heap={}\n",
					   device_supports_extension(physical_device, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) ? "true"
																										 : "false");
	out += fmt::format("extension.VK_KHR_maintenance5={}\n",
					   device_supports_extension(physical_device, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) ? "true"
																							 : "false");
	out += fmt::format("extension.VK_KHR_extended_flags={}\n",
					   device_supports_extension(physical_device, VK_KHR_EXTENDED_FLAGS_EXTENSION_NAME) ? "true"
																						  : "false");
	out += fmt::format("extension.VK_KHR_shader_untyped_pointers={}\n",
					   device_supports_extension(physical_device, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)
							   ? "true"
							   : "false");
	out += fmt::format("extension.VK_KHR_shader_bfloat16={}\n",
					   device_supports_extension(physical_device, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME) ? "true"
																										 : "false");
	out += fmt::format("extension.VK_KHR_shader_integer_dot_product={}\n",
					   device_supports_extension(physical_device, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)
							   ? "true"
							   : "false");
	out += fmt::format("extension.VK_KHR_ray_query={}\n",
					   device_supports_extension(physical_device, VK_KHR_RAY_QUERY_EXTENSION_NAME) ? "true" : "false");
	out += fmt::format("extension.VK_KHR_acceleration_structure={}\n",
					   device_supports_extension(physical_device, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
							   ? "true"
							   : "false");
	out += fmt::format("extension.VK_KHR_deferred_host_operations={}\n",
					   device_supports_extension(physical_device, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)
							   ? "true"
							   : "false");
	out += fmt::format(
			"extension.VK_KHR_buffer_device_address={}\n",
			device_supports_extension(physical_device, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) ? "true" : "false");
	out += fmt::format("extension.VK_KHR_shader_clock={}\n",
					   device_supports_extension(physical_device, VK_KHR_SHADER_CLOCK_EXTENSION_NAME) ? "true"
																									  : "false");
	out += fmt::format(
			"extension.VK_EXT_subgroup_size_control={}\n",
			device_supports_extension(physical_device, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) ? "true" : "false");
	bool const has_khr_coop = device_supports_extension(physical_device, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
	out += fmt::format("extension.VK_KHR_cooperative_matrix={}\n", has_khr_coop ? "true" : "false");
	if (has_khr_coop) {
		auto get_coop_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
				vkGetInstanceProcAddr(scope.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
		if (get_coop_props != nullptr) {
			uint32_t coop_count = 0;
			if (get_coop_props(physical_device, &coop_count, nullptr) == VK_SUCCESS && coop_count > 0) {
				std::vector<VkCooperativeMatrixPropertiesKHR> coop_props(coop_count);
				for (auto &p: coop_props) {
					p		= {};
					p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
					p.pNext = nullptr;
				}
				if (get_coop_props(physical_device, &coop_count, coop_props.data()) == VK_SUCCESS) {
					out += fmt::format("coop_matrix.property_count={}\n", coop_count);
					for (uint32_t i = 0; i < coop_count; ++i) {
						const auto &p = coop_props[i];

						auto type_to_string = [](VkComponentTypeKHR component_type) {
							using namespace std::string_view_literals;
							switch (component_type) {
#define CASE(X)                                                                                                        \
	case X:                                                                                                            \
		return #X##sv;
								CASE(VK_COMPONENT_TYPE_FLOAT16_KHR)
								CASE(VK_COMPONENT_TYPE_FLOAT32_KHR)
								CASE(VK_COMPONENT_TYPE_FLOAT64_KHR)
								CASE(VK_COMPONENT_TYPE_SINT8_KHR)
								CASE(VK_COMPONENT_TYPE_SINT16_KHR)
								CASE(VK_COMPONENT_TYPE_SINT32_KHR)
								CASE(VK_COMPONENT_TYPE_SINT64_KHR)
								CASE(VK_COMPONENT_TYPE_UINT8_KHR)
								CASE(VK_COMPONENT_TYPE_UINT16_KHR)
								CASE(VK_COMPONENT_TYPE_UINT32_KHR)
								CASE(VK_COMPONENT_TYPE_UINT64_KHR)
								CASE(VK_COMPONENT_TYPE_BFLOAT16_KHR)
								CASE(VK_COMPONENT_TYPE_SINT8_PACKED_NV)
								CASE(VK_COMPONENT_TYPE_UINT8_PACKED_NV)
								CASE(VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT)
								CASE(VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT)
#undef CASE
								default:
									return "Unknown Type Name"sv;
							}
						};
						auto scope_to_string = [](VkScopeKHR scope) {
							using namespace std::string_view_literals;
							switch (scope) {
#define CASE(X)                                                                                                        \
	case X:                                                                                                            \
		return #X##sv;
								CASE(VK_SCOPE_DEVICE_KHR)
								CASE(VK_SCOPE_WORKGROUP_KHR)
								CASE(VK_SCOPE_SUBGROUP_KHR)
								CASE(VK_SCOPE_QUEUE_FAMILY_KHR)
#undef CASE
								default:
									return "Unknown Scope"sv;
							}
						};

						out += fmt::format("coop_matrix.property[{}].m_size={}\n", i, p.MSize);
						out += fmt::format("coop_matrix.property[{}].n_size={}\n", i, p.NSize);
						out += fmt::format("coop_matrix.property[{}].k_size={}\n", i, p.KSize);
						out += fmt::format("coop_matrix.property[{}].a_type={}\n", i, type_to_string(p.AType));
						out += fmt::format("coop_matrix.property[{}].b_type={}\n", i, type_to_string(p.BType));
						out += fmt::format("coop_matrix.property[{}].c_type={}\n", i, type_to_string(p.CType));
						out += fmt::format("coop_matrix.property[{}].result_type={}\n", i,
										   type_to_string(p.ResultType));
						out += fmt::format("coop_matrix.property[{}].scope={}\n", i, scope_to_string(p.scope));
						out += fmt::format("coop_matrix.property[{}].saturating_accumulation={}\n", i,
										   p.saturatingAccumulation == VK_TRUE ? "true" : "false");

						out += fmt::format(R"(
  {{
    .m_size                  = {},
    .n_size                  = {},
    .k_size                  = {},
    .a_type                  = {},
    .b_type                  = {},
    .c_type                  = {},
    .result_type             = {},
    .scope                   = {},
    .saturating_accumulation = {},
  }}
)",
										   p.MSize, p.NSize, p.KSize, type_to_string(p.AType), type_to_string(p.BType),
										   type_to_string(p.CType), type_to_string(p.ResultType), scope_to_string(p.scope),
										   p.saturatingAccumulation == VK_TRUE ? "true" : "false");
					}
				}
			} else {
				out += "coop_matrix.property_count=0\n";
			}
		} else {
			out += "coop_matrix.query=unavailable\n";
		}
	} else {
		out += "coop_matrix.property_count=0\n";
	}

	out_text = out;
	return runtime_ok();
}

RuntimeResult query_max_supported_spirv_version(const RuntimeConfig &config, SpirvTargetVersion &out_version) {
	(void) config;
	VkApplicationInfo const app_info = {
			.sType				= VK_STRUCTURE_TYPE_APPLICATION_INFO,
			.pNext				= nullptr,
			.pApplicationName	= "shader_explorer",
			.applicationVersion = VK_MAKE_VERSION(1, 0, 0),
			.pEngineName		= "shader_explorer engine",
			.engineVersion		= VK_MAKE_VERSION(1, 0, 0),
			.apiVersion			= VK_API_VERSION_1_4,
	};

	InstanceScope			   scope;
	VkInstanceCreateInfo const instance_ci = {
			.sType					 = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
			.pNext					 = nullptr,
			.flags					 = 0,
			.pApplicationInfo		 = &app_info,
			.enabledLayerCount		 = 0,
			.ppEnabledLayerNames	 = nullptr,
			.enabledExtensionCount	 = 0,
			.ppEnabledExtensionNames = nullptr,
	};
	if (vkCreateInstance(&instance_ci, nullptr, &scope.instance) != VK_SUCCESS) {
		return runtime_fail(RuntimeFailure::VkCreateInstanceFailed);
	}

	uint32_t	   device_count		= 0;
	VkResult const enumerate_result = vkEnumeratePhysicalDevices(scope.instance, &device_count, nullptr);
	if (enumerate_result != VK_SUCCESS) { return runtime_fail(RuntimeFailure::VkEnumeratePhysicalDevicesFailed); }
	if (device_count == 0) { return runtime_fail(RuntimeFailure::NoPhysicalDevice); }

	std::vector<VkPhysicalDevice> devices(device_count);
	vkEnumeratePhysicalDevices(scope.instance, &device_count, devices.data());
	VkPhysicalDevice physical_device = devices[0];

	VkPhysicalDeviceProperties props = {
			.apiVersion		   = 0,
			.driverVersion	   = 0,
			.vendorID		   = 0,
			.deviceID		   = 0,
			.deviceType		   = VK_PHYSICAL_DEVICE_TYPE_OTHER,
			.deviceName		   = "",
			.pipelineCacheUUID = {},
			.limits			   = {},
			.sparseProperties  = {},
	};
	vkGetPhysicalDeviceProperties(physical_device, &props);
	const uint32_t api				 = props.apiVersion;
	const bool	   has_spirv_1_4_ext = device_supports_extension(physical_device, VK_KHR_SPIRV_1_4_EXTENSION_NAME);

	if (api >= VK_API_VERSION_1_3) {
		out_version = SpirvTargetVersion::V16;
	} else if (api >= VK_API_VERSION_1_2) {
		out_version = SpirvTargetVersion::V15;
	} else if (api >= VK_API_VERSION_1_1) {
		out_version = has_spirv_1_4_ext ? SpirvTargetVersion::V14 : SpirvTargetVersion::V13;
	} else {
		out_version = SpirvTargetVersion::V10;
	}

	return runtime_ok();
}

RuntimeResult run_pipeline_dump(const std::vector<uint32_t> &spirv, const RuntimeDumpOptions &options,
								const RuntimeConfig &config, std::string &out_text) {
	ResolvedRuntimeConfig	 cfg = resolve_runtime_config(config);
	ShaderRequirements const req = analyze_spirv_requirements(spirv);
	ComputeExtensionFeatures enabled_compute_features = req.compute_extensions;
	if (req.needs_descriptor_heap) { cfg.binding_model = BindingModel::DescriptorHeap; }
	if (cfg.binding_model == BindingModel::DescriptorHeap && !req.needs_descriptor_heap) {
		return runtime_fail(RuntimeFailure::DescriptorHeapShaderRequired);
	}
	if (!req.unhandled_extensions.empty()) {
		return runtime_fail(RuntimeFailure::UnhandledSpirvExtensions,
							format_unhandled_extensions(req.unhandled_extensions));
	}
	if (!req.unhandled_capabilities.empty()) {
		return runtime_fail(RuntimeFailure::UnhandledSpirvCapabilities,
							format_unhandled_capabilities(req.unhandled_capabilities));
	}

	VkApplicationInfo const app_info = {
			.sType				= VK_STRUCTURE_TYPE_APPLICATION_INFO,
			.pNext				= nullptr,
			.pApplicationName	= "shader_explorer",
			.applicationVersion = VK_MAKE_VERSION(1, 0, 0),
			.pEngineName		= "shader_explorer engine",
			.engineVersion		= VK_MAKE_VERSION(1, 0, 0),
			.apiVersion			= VK_API_VERSION_1_4,
	};

	VkInstance				   instance	   = VK_NULL_HANDLE;
	VkInstanceCreateInfo const instance_ci = {
			.sType					 = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
			.pNext					 = nullptr,
			.flags					 = 0,
			.pApplicationInfo		 = &app_info,
			.enabledLayerCount		 = 0,
			.ppEnabledLayerNames	 = nullptr,
			.enabledExtensionCount	 = 0,
			.ppEnabledExtensionNames = nullptr,
	};
	if (vkCreateInstance(&instance_ci, nullptr, &instance) != VK_SUCCESS) {
		return runtime_fail(RuntimeFailure::VkCreateInstanceFailed);
	}

	uint32_t	   device_count		= 0;
	VkResult const enumerate_result = vkEnumeratePhysicalDevices(instance, &device_count, nullptr);
	if (enumerate_result != VK_SUCCESS) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::VkEnumeratePhysicalDevicesFailed);
	}
	if (device_count == 0) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::NoPhysicalDevice);
	}

	std::vector<VkPhysicalDevice> devices(device_count);
	vkEnumeratePhysicalDevices(instance, &device_count, devices.data());

	VkPhysicalDevice		   physical_device		 = devices[0];
	VkPhysicalDeviceProperties physical_device_props = {
			.apiVersion		   = 0,
			.driverVersion	   = 0,
			.vendorID		   = 0,
			.deviceID		   = 0,
			.deviceType		   = VK_PHYSICAL_DEVICE_TYPE_OTHER,
			.deviceName		   = "",
			.pipelineCacheUUID = {},
			.limits			   = {},
			.sparseProperties  = {},
	};
	vkGetPhysicalDeviceProperties(physical_device, &physical_device_props);
	bool const has_vulkan_1_1 = physical_device_props.apiVersion >= VK_API_VERSION_1_1;
	bool const has_vulkan_1_2 = physical_device_props.apiVersion >= VK_API_VERSION_1_2;
	bool const has_vulkan_1_3 = physical_device_props.apiVersion >= VK_API_VERSION_1_3;
	bool const has_vulkan_1_4 = physical_device_props.apiVersion >= VK_API_VERSION_1_4;
	// We target Vulkan 1.0 as baseline behavior. For features promoted to core, we accept
	// either path:
	// - core version is high enough, or
	// - extension is present on lower core versions.
	// This keeps older platforms viable while still enabling newer features when available.
	bool const needs_subgroup_size_control = cfg.required_subgroup_size > 0 || cfg.require_full_subgroups;
	bool const needs_subgroup_rotate	   = (req.required_subgroup_ops & VK_SUBGROUP_FEATURE_ROTATE_BIT) != 0U;
	bool const needs_subgroup_rotate_clustered =
			(req.required_subgroup_ops & VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT) != 0U;
	bool const needs_compute_shader_derivatives =
			req.needs_compute_derivative_group_quads || req.needs_compute_derivative_group_linear;
	bool const needs_variable_pointers = req.needs_variable_pointers_storage_buffer || req.needs_variable_pointers;
	bool const needs_workgroup_memory_explicit_layout =
			req.needs_workgroup_memory_explicit_layout ||
			req.needs_workgroup_memory_explicit_layout_scalar ||
			req.needs_workgroup_memory_explicit_layout_8bit ||
			req.needs_workgroup_memory_explicit_layout_16bit;
	bool const needs_shader_constant_data = req.needs_shader_constant_data || req.needs_shader_abort;
	int const queue_family = select_compute_queue(physical_device);
	if (queue_family < 0) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::NoComputeQueue);
	}

	std::vector<const char *> requested_extensions;
	auto					  request_extension = [&](const char *ext) {
		if (std::ranges::any_of(requested_extensions,
							   [ext](const char *existing) { return std::strcmp(existing, ext) == 0; })) {
			return;
		}
		requested_extensions.push_back(ext);
	};
	bool const supports_pipeline_exec =
			device_supports_extension(physical_device, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

	if (!supports_pipeline_exec) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::PipelineExecutableUnsupported);
	}

	if (supports_pipeline_exec) { request_extension(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME); }
	if (needs_subgroup_size_control && !has_vulkan_1_3) {
		if (!device_supports_extension(physical_device, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionSubgroupSizeControl);
		}
		request_extension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
	}
	if ((needs_subgroup_rotate || needs_subgroup_rotate_clustered) && !has_vulkan_1_4) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderSubgroupRotate);
		}
		request_extension(VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME);
	}
	if (req.needs_shader_float_controls2 && !has_vulkan_1_4) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderFloatControls2);
		}
		request_extension(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME);
	}
	if (req.needs_shader_expect_assume && !has_vulkan_1_4) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderExpectAssume);
		}
		request_extension(VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME);
	}
	if (needs_compute_shader_derivatives) {
		if (!device_supports_extension(physical_device, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionComputeShaderDerivatives);
		}
		request_extension(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
	}
	if (req.needs_shader_maximal_reconvergence) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderMaximalReconvergence);
		}
		request_extension(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
	}
	if (req.needs_shader_quad_control) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderQuadControl);
		}
		request_extension(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME);
	}
	if (req.needs_shader_subgroup_uniform_control_flow) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderSubgroupUniformControlFlow);
		}
		request_extension(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
	}
	if (req.needs_zero_initialize_workgroup_memory && !has_vulkan_1_3) {
		if (!device_supports_extension(physical_device, VK_KHR_ZERO_INITIALIZE_WORKGROUP_MEMORY_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionZeroInitializeWorkgroupMemory);
		}
		request_extension(VK_KHR_ZERO_INITIALIZE_WORKGROUP_MEMORY_EXTENSION_NAME);
	}
	if (needs_variable_pointers && !has_vulkan_1_1) {
		if (!device_supports_extension(physical_device, VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionVariablePointers);
		}
		request_extension(VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME);
	}
	auto require_extension = [&](bool needed, const char *name,
								 RuntimeFailure failure) -> std::optional<RuntimeResult> {
		if (!needed) { return std::nullopt; }
		if (!device_supports_extension(physical_device, name)) { return runtime_fail(failure); }
		request_extension(name);
		return std::nullopt;
	};
	for (auto const &[needed, name]: {
				 std::pair{enabled_compute_features.core_builtins.shaderCoreBuiltins == VK_TRUE,
						   VK_ARM_SHADER_CORE_BUILTINS_EXTENSION_NAME},
				 std::pair{enabled_compute_features.integer_functions.shaderIntegerFunctions2 == VK_TRUE,
						   VK_INTEL_SHADER_INTEGER_FUNCTIONS_2_EXTENSION_NAME},
				 std::pair{req.uses_cooperative_matrix_maintenance1 || enabled_compute_features.uses_matrix_operations(),
						   VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME},
				 std::pair{enabled_compute_features.maintenance8.maintenance8 == VK_TRUE,
						   VK_KHR_MAINTENANCE_8_EXTENSION_NAME},
		 }) {
		auto failure = require_extension(needed, name, RuntimeFailure::MissingComputeShaderExtension);
		if (failure) {
			vkDestroyInstance(instance, nullptr);
			failure->detail = name;
			return *failure;
		}
	}
	if (auto failure = require_extension(req.uses_spv_8bit_storage && !has_vulkan_1_2,
			VK_KHR_8BIT_STORAGE_EXTENSION_NAME, RuntimeFailure::MissingExtension8BitStorage)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_spv_16bit_storage && !has_vulkan_1_1,
			VK_KHR_16BIT_STORAGE_EXTENSION_NAME, RuntimeFailure::MissingExtension16BitStorage)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension((req.needs_int8 || req.needs_float16) && !has_vulkan_1_2,
			VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME, RuntimeFailure::MissingExtensionShaderFloat16Int8)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_storage_buffer_storage_class && !has_vulkan_1_1,
			VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME,
			RuntimeFailure::MissingExtensionStorageBufferStorageClass)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_descriptor_indexing && !has_vulkan_1_2,
			VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME, RuntimeFailure::MissingExtensionDescriptorIndexing)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_vulkan_memory_model && !has_vulkan_1_2,
			VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME, RuntimeFailure::MissingExtensionVulkanMemoryModel)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_device_group && !has_vulkan_1_1,
			VK_KHR_DEVICE_GROUP_EXTENSION_NAME, RuntimeFailure::MissingExtensionDeviceGroup)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_non_semantic_info && !has_vulkan_1_3,
			VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME, RuntimeFailure::MissingExtensionShaderNonSemanticInfo)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_legacy_subgroup_ballot,
			VK_EXT_SHADER_SUBGROUP_BALLOT_EXTENSION_NAME, RuntimeFailure::MissingExtensionShaderSubgroupBallot)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_extension(req.uses_legacy_subgroup_vote,
			VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME, RuntimeFailure::MissingExtensionShaderSubgroupVote)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	bool const uses_float_controls = req.denorm_preserve_widths != 0U || req.denorm_flush_to_zero_widths != 0U ||
			req.signed_zero_inf_nan_preserve_widths != 0U || req.rounding_mode_rte_widths != 0U ||
			req.rounding_mode_rtz_widths != 0U;
	if (auto failure = require_extension(uses_float_controls && !has_vulkan_1_2,
			VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME, RuntimeFailure::MissingExtensionShaderFloatControls)) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (req.needs_scalar_block_layout && !has_vulkan_1_2) {
		if (!device_supports_extension(physical_device, VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionScalarBlockLayout);
		}
		request_extension(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
	}
	if (req.needs_shader_subgroup_extended_types && !has_vulkan_1_2) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderSubgroupExtendedTypes);
		}
		request_extension(VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME);
	}
	if (needs_workgroup_memory_explicit_layout) {
		if (!device_supports_extension(physical_device, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionWorkgroupMemoryExplicitLayout);
		}
		request_extension(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
	}
	if (req.needs_shader_abort) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_ABORT_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderAbort);
		}
		if (!device_supports_extension(physical_device, VK_KHR_DEVICE_FAULT_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionDeviceFault);
		}
		request_extension(VK_KHR_DEVICE_FAULT_EXTENSION_NAME);
		request_extension(VK_KHR_SHADER_ABORT_EXTENSION_NAME);
	}
	if (needs_shader_constant_data) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_CONSTANT_DATA_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderConstantData);
		}
		request_extension(VK_KHR_SHADER_CONSTANT_DATA_EXTENSION_NAME);
	}
	if (req.needs_shader_replicated_composites) {
		if (!device_supports_extension(physical_device, VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderReplicatedComposites);
		}
		request_extension(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
	}
	if (req.needs_shader_relaxed_extended_instruction) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_RELAXED_EXTENDED_INSTRUCTION_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderRelaxedExtendedInstruction);
		}
		request_extension(VK_KHR_SHADER_RELAXED_EXTENDED_INSTRUCTION_EXTENSION_NAME);
	}
	if (req.uses_shader_fma) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_FMA_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderFma);
		}
		request_extension(VK_KHR_SHADER_FMA_EXTENSION_NAME);
	}
	if (req.needs_shader_split_barrier) {
		if (!device_supports_extension(physical_device, VK_EXT_SHADER_SPLIT_BARRIER_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderSplitBarrier);
		}
		request_extension(VK_EXT_SHADER_SPLIT_BARRIER_EXTENSION_NAME);
	}
	if (req.uses_shader_atomic_float) {
		if (!device_supports_extension(physical_device, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderAtomicFloat);
		}
		request_extension(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
	}
	if (req.uses_shader_atomic_float2) {
		if (!device_supports_extension(physical_device, VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderAtomicFloat2);
		}
		request_extension(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
	}
	if (req.needs_shader_float8 || req.needs_shader_float8_cooperative_matrix) {
		if (!device_supports_extension(physical_device, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderFloat8);
		}
		request_extension(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
	}
	if (req.needs_shader_float16_vector_atomics) {
		if (!device_supports_extension(physical_device, VK_NV_SHADER_ATOMIC_FLOAT16_VECTOR_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderAtomicFloat16Vector);
		}
		request_extension(VK_NV_SHADER_ATOMIC_FLOAT16_VECTOR_EXTENSION_NAME);
	}
	if (req.needs_shader_image_int64_atomics) {
		if (!device_supports_extension(physical_device, VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderImageAtomicInt64);
		}
		request_extension(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
	}
	if (req.needs_shader_uniform_buffer_unsized_array) {
		if (!device_supports_extension(physical_device,
									   VK_EXT_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderUniformBufferUnsizedArray);
		}
		request_extension(VK_EXT_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_EXTENSION_NAME);
	}

	if (cfg.binding_model == BindingModel::PushDescriptor) {
		if (!has_vulkan_1_4) {
			if (!device_supports_extension(physical_device, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
				vkDestroyInstance(instance, nullptr);
				return runtime_fail(RuntimeFailure::MissingExtensionPushDescriptor);
			}
			request_extension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
		}
	}

	if (cfg.binding_model == BindingModel::DescriptorBuffer) {
		if (!device_supports_extension(physical_device, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionDescriptorBuffer);
		}
		request_extension(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
	}

	if (cfg.binding_model == BindingModel::DescriptorHeap) {
		if (!device_supports_extension(physical_device, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionDescriptorHeap);
		}
		if (!has_vulkan_1_4) {
			if (device_supports_extension(physical_device, VK_KHR_EXTENDED_FLAGS_EXTENSION_NAME)) {
				request_extension(VK_KHR_EXTENDED_FLAGS_EXTENSION_NAME);
			} else if (device_supports_extension(physical_device, VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) {
				request_extension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
			} else {
				vkDestroyInstance(instance, nullptr);
				return runtime_fail(RuntimeFailure::MissingExtensionExtendedFlags);
			}
		}
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderUntypedPointers);
		}
		request_extension(VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME);
		request_extension(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
	}

	bool const needs_untyped_pointers =
			req.needs_shader_untyped_pointers || cfg.binding_model == BindingModel::DescriptorHeap;
	if (needs_untyped_pointers && cfg.binding_model != BindingModel::DescriptorHeap) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderUntypedPointers);
		}
		request_extension(VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME);
	}
	bool const needs_bfloat16 =
			req.needs_bfloat16_type || req.needs_bfloat16_dot_product || req.needs_bfloat16_cooperative_matrix;
	if (needs_bfloat16) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderBfloat16);
		}
		request_extension(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
	}
	if (req.needs_integer_dot_product && !has_vulkan_1_3) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderIntegerDotProduct);
		}
		request_extension(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
	}
	if ((req.needs_buffer_int64_atomics || req.needs_shared_int64_atomics) && !has_vulkan_1_2) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderAtomicInt64);
		}
		request_extension(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME);
	}
	if (req.needs_ray_query) {
		if (!device_supports_extension(physical_device, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionRayQuery);
		}
		if (!device_supports_extension(physical_device, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionAccelerationStructure);
		}
		if (!device_supports_extension(physical_device, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionDeferredHostOperations);
		}
		request_extension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
		request_extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
		request_extension(VK_KHR_RAY_QUERY_EXTENSION_NAME);
	}
	if (req.needs_ray_tracing_maintenance1) {
		if (!device_supports_extension(physical_device, VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionRayTracingMaintenance1);
		}
		request_extension(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
	}
	if (req.needs_ray_query_position_fetch) {
		if (!device_supports_extension(physical_device, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionRayTracingPositionFetch);
		}
		request_extension(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
	}

	bool const needs_bda = cfg.enable_bda || req.needs_physical_storage_buffer_addresses || req.needs_ray_query ||
						   cfg.binding_model == BindingModel::DescriptorHeap;
	if (needs_bda && !has_vulkan_1_2) {
		if (!device_supports_extension(physical_device, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionBufferDeviceAddress);
		}
		request_extension(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
	}

	if (req.uses_shader_clock) {
		if (!device_supports_extension(physical_device, VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionShaderClock);
		}
		request_extension(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
	}

	if (req.uses_cooperative_matrix) {
		if (!device_supports_extension(physical_device, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingExtensionCooperativeMatrix);
		}
		request_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
	}

	constexpr float				  priority = 1.0F;
	VkDeviceQueueCreateInfo const queue_ci = {
			.sType			  = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
			.pNext			  = nullptr,
			.flags			  = 0,
			.queueFamilyIndex = uint32_t(queue_family),
			.queueCount		  = 1,
			.pQueuePriorities = &priority,
	};

	VkDeviceCreateInfo device_ci = {
			.sType					 = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
			.pNext					 = nullptr,
			.flags					 = 0,
			.queueCreateInfoCount	 = 1,
			.pQueueCreateInfos		 = &queue_ci,
			.enabledLayerCount		 = 0,
			.ppEnabledLayerNames	 = nullptr,
			.enabledExtensionCount	 = uint32_t(requested_extensions.size()),
			.ppEnabledExtensionNames = requested_extensions.data(),
			.pEnabledFeatures		 = nullptr,
	};

	VkPhysicalDeviceFloatControlsProperties float_controls_props{};
	float_controls_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
	float_controls_props.pNext = nullptr;
	VkPhysicalDeviceSubgroupSizeControlProperties subgroup_size_props = {
			.sType						  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
			.pNext						  = &float_controls_props,
			.minSubgroupSize			  = 0,
			.maxSubgroupSize			  = 0,
			.maxComputeWorkgroupSubgroups = 0,
			.requiredSubgroupSizeStages	  = 0,
	};
	VkPhysicalDeviceSubgroupProperties subgroup_props = {
			.sType					   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
			.pNext					   = &subgroup_size_props,
			.subgroupSize			   = 0,
			.supportedStages		   = 0,
			.supportedOperations	   = 0,
			.quadOperationsInAllStages = VK_FALSE,
	};
	VkPhysicalDeviceProperties2 subgroup_props2 = {
			.sType		= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
			.pNext		= &subgroup_props,
			.properties = {},
	};
	vkGetPhysicalDeviceProperties2(physical_device, &subgroup_props2);
	auto require_float_control_widths = [&](uint8_t widths, VkBool32 float16, VkBool32 float32,
										   VkBool32 float64, std::string_view mode) -> std::optional<RuntimeResult> {
		if (((widths & 1U) != 0U && float16 != VK_TRUE) ||
			((widths & 2U) != 0U && float32 != VK_TRUE) ||
			((widths & 4U) != 0U && float64 != VK_TRUE)) {
			return runtime_fail(RuntimeFailure::MissingFeatureShaderFloatControls,
							fmt::format("mode={}, widths=0x{:x}", mode, widths));
		}
		return std::nullopt;
	};
	if (auto failure = require_float_control_widths(
			req.denorm_preserve_widths, float_controls_props.shaderDenormPreserveFloat16,
			float_controls_props.shaderDenormPreserveFloat32, float_controls_props.shaderDenormPreserveFloat64,
			"DenormPreserve")) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_float_control_widths(
			req.denorm_flush_to_zero_widths, float_controls_props.shaderDenormFlushToZeroFloat16,
			float_controls_props.shaderDenormFlushToZeroFloat32, float_controls_props.shaderDenormFlushToZeroFloat64,
			"DenormFlushToZero")) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_float_control_widths(
			req.signed_zero_inf_nan_preserve_widths, float_controls_props.shaderSignedZeroInfNanPreserveFloat16,
			float_controls_props.shaderSignedZeroInfNanPreserveFloat32,
			float_controls_props.shaderSignedZeroInfNanPreserveFloat64, "SignedZeroInfNanPreserve")) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_float_control_widths(
			req.rounding_mode_rte_widths, float_controls_props.shaderRoundingModeRTEFloat16,
			float_controls_props.shaderRoundingModeRTEFloat32, float_controls_props.shaderRoundingModeRTEFloat64,
			"RoundingModeRTE")) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}
	if (auto failure = require_float_control_widths(
			req.rounding_mode_rtz_widths, float_controls_props.shaderRoundingModeRTZFloat16,
			float_controls_props.shaderRoundingModeRTZFloat32, float_controls_props.shaderRoundingModeRTZFloat64,
			"RoundingModeRTZ")) {
		vkDestroyInstance(instance, nullptr);
		return *failure;
	}

	VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap_features{};
	descriptor_heap_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT;
	descriptor_heap_features.pNext = nullptr;
	VkPhysicalDeviceShaderFloat8FeaturesEXT shader_float8_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
			.pNext = &descriptor_heap_features,
			.shaderFloat8 = VK_FALSE,
			.shaderFloat8CooperativeMatrix = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic_float2_features{};
	atomic_float2_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
	atomic_float2_features.pNext = &shader_float8_features;
	VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR ray_tracing_maintenance1_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
			.pNext = &atomic_float2_features,
			.rayTracingMaintenance1 = VK_FALSE,
			.rayTracingPipelineTraceRaysIndirect2 = VK_FALSE,
	};
	VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR ray_tracing_position_fetch_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
			.pNext = &ray_tracing_maintenance1_features,
			.rayTracingPositionFetch = VK_FALSE,
	};
	VkPhysicalDeviceShaderUniformBufferUnsizedArrayFeaturesEXT uniform_buffer_unsized_array_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_FEATURES_EXT,
			.pNext = &ray_tracing_position_fetch_features,
			.shaderUniformBufferUnsizedArray = VK_FALSE,
	};
	VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
			.pNext = &uniform_buffer_unsized_array_features,
			.shaderImageInt64Atomics = VK_FALSE,
			.sparseImageInt64Atomics = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloat16VectorFeaturesNV atomic_float16_vector_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT16_VECTOR_FEATURES_NV,
			.pNext = &image_atomic_int64_features,
			.shaderFloat16VectorAtomics = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_features{};
	atomic_float_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
	atomic_float_features.pNext = &atomic_float16_vector_features;
	VkPhysicalDeviceShaderSplitBarrierFeaturesEXT split_barrier_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_FEATURES_EXT,
			.pNext = &atomic_float_features,
			.shaderSplitBarrier = VK_FALSE,
	};
	VkPhysicalDeviceShaderAbortFeaturesKHR shader_abort_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ABORT_FEATURES_KHR,
			.pNext = &split_barrier_features,
			.shaderAbort = VK_FALSE,
	};
	VkPhysicalDeviceShaderFmaFeaturesKHR shader_fma_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR,
			.pNext = &shader_abort_features,
			.shaderFmaFloat16 = VK_FALSE,
			.shaderFmaFloat32 = VK_FALSE,
			.shaderFmaFloat64 = VK_FALSE,
	};
	VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_buffer_features = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
			.pNext								= &shader_fma_features,
			.descriptorBuffer					= VK_FALSE,
			.descriptorBufferCaptureReplay		= VK_FALSE,
			.descriptorBufferImageLayoutIgnored = VK_FALSE,
			.descriptorBufferPushDescriptors	= VK_FALSE,
	};
	VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeline_exec_features = {
			.sType					= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
			.pNext					= &descriptor_buffer_features,
			.pipelineExecutableInfo = VK_TRUE,
	};
	VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_size_control_features = {
			.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
			.pNext				  = &pipeline_exec_features,
			.subgroupSizeControl  = VK_FALSE,
			.computeFullSubgroups = VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupRotateFeatures subgroup_rotate_features = {
			.sType						   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES,
			.pNext						   = &subgroup_size_control_features,
			.shaderSubgroupRotate		   = VK_FALSE,
			.shaderSubgroupRotateClustered = VK_FALSE,
	};
	VkPhysicalDeviceRayQueryFeaturesKHR ray_query_features = {
			.sType	  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
			.pNext	  = &subgroup_rotate_features,
			.rayQuery = VK_FALSE,
	};
	VkPhysicalDeviceAccelerationStructureFeaturesKHR accel_struct_features = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
			.pNext								= &ray_query_features,
			.accelerationStructure				= VK_FALSE,
			.accelerationStructureCaptureReplay = VK_FALSE,
			.accelerationStructureIndirectBuild = VK_FALSE,
			.accelerationStructureHostCommands	= VK_FALSE,
			.descriptorBindingAccelerationStructureUpdateAfterBind = VK_FALSE,
	};
	VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated_composites_features = {
			.sType					   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
			.pNext					   = &accel_struct_features,
			.shaderReplicatedComposites = VK_FALSE,
	};
	VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR relaxed_extended_instruction_features = {
			.sType							 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR,
			.pNext							 = &replicated_composites_features,
			.shaderRelaxedExtendedInstruction = VK_FALSE,
	};
	VkPhysicalDeviceShaderConstantDataFeaturesKHR shader_constant_data_features = {
			.sType			   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CONSTANT_DATA_FEATURES_KHR,
			.pNext			   = &relaxed_extended_instruction_features,
			.shaderConstantData = VK_FALSE,
	};
	VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR workgroup_memory_explicit_layout_features = {
			.sType										 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
			.pNext										 = &shader_constant_data_features,
			.workgroupMemoryExplicitLayout				 = VK_FALSE,
			.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_FALSE,
			.workgroupMemoryExplicitLayout8BitAccess	 = VK_FALSE,
			.workgroupMemoryExplicitLayout16BitAccess	 = VK_FALSE,
	};
	VkPhysicalDeviceVariablePointersFeatures variable_pointers_features = {
			.sType						   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
			.pNext						   = &workgroup_memory_explicit_layout_features,
			.variablePointersStorageBuffer = VK_FALSE,
			.variablePointers			   = VK_FALSE,
	};
	VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures zero_init_workgroup_features = {
			.sType								 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
			.pNext								 = &variable_pointers_features,
			.shaderZeroInitializeWorkgroupMemory = VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR subgroup_uniform_control_flow_features = {
			.sType							  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR,
			.pNext							  = &zero_init_workgroup_features,
			.shaderSubgroupUniformControlFlow = VK_FALSE,
	};
	VkPhysicalDeviceShaderQuadControlFeaturesKHR quad_control_features = {
			.sType			   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR,
			.pNext			   = &subgroup_uniform_control_flow_features,
			.shaderQuadControl = VK_FALSE,
	};
	VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maximal_reconvergence_features = {
			.sType					   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
			.pNext					   = &quad_control_features,
			.shaderMaximalReconvergence = VK_FALSE,
	};
	VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR compute_derivatives_features = {
			.sType						  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
			.pNext						  = &maximal_reconvergence_features,
			.computeDerivativeGroupQuads  = VK_FALSE,
			.computeDerivativeGroupLinear = VK_FALSE,
	};
	VkPhysicalDeviceShaderIntegerDotProductFeatures integer_dot_product_features = {
			.sType					 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
			.pNext					 = &compute_derivatives_features,
			.shaderIntegerDotProduct = VK_FALSE,
	};
	VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat16_features = {
			.sType							 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
			.pNext							 = &integer_dot_product_features,
			.shaderBFloat16Type				 = VK_FALSE,
			.shaderBFloat16DotProduct		 = VK_FALSE,
			.shaderBFloat16CooperativeMatrix = VK_FALSE,
	};
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative_matrix_features = {
			.sType								 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
			.pNext								 = &bfloat16_features,
			.cooperativeMatrix					 = VK_FALSE,
			.cooperativeMatrixRobustBufferAccess = VK_FALSE,
	};
	VkPhysicalDeviceShaderClockFeaturesKHR shader_clock_features = {
			.sType				 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
			.pNext				 = &cooperative_matrix_features,
			.shaderSubgroupClock = VK_FALSE,
			.shaderDeviceClock	 = VK_FALSE,
	};
	VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untyped_ptr_features = {
			.sType				   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
			.pNext				   = &shader_clock_features,
			.shaderUntypedPointers = VK_FALSE,
	};
	VkPhysicalDeviceShaderFloatControls2Features shader_float_controls2_features = {
			.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES,
			.pNext				  = &untyped_ptr_features,
			.shaderFloatControls2 = VK_FALSE,
	};
	VkPhysicalDeviceShaderExpectAssumeFeatures shader_expect_assume_features = {
			.sType				= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES,
			.pNext				= &shader_float_controls2_features,
			.shaderExpectAssume = VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures shader_subgroup_extended_types_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
			.pNext = &shader_expect_assume_features,
			.shaderSubgroupExtendedTypes = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicInt64Features shader_atomic_int64_features = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
			.pNext = &shader_subgroup_extended_types_features,
			.shaderBufferInt64Atomics = VK_FALSE,
			.shaderSharedInt64Atomics = VK_FALSE,
	};
	VkPhysicalDevice16BitStorageFeatures storage16_features = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
			.pNext								= &shader_atomic_int64_features,
			.storageBuffer16BitAccess			= VK_FALSE,
			.uniformAndStorageBuffer16BitAccess = VK_FALSE,
			.storagePushConstant16				= VK_FALSE,
			.storageInputOutput16				= VK_FALSE,
	};
	VkPhysicalDeviceVulkan14Features vk14_features = {
			.sType									= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
			.pNext									= &storage16_features,
			.globalPriorityQuery					= VK_FALSE,
			.shaderSubgroupRotate					= VK_FALSE,
			.shaderSubgroupRotateClustered			= VK_FALSE,
			.shaderFloatControls2					= VK_FALSE,
			.shaderExpectAssume						= VK_FALSE,
			.rectangularLines						= VK_FALSE,
			.bresenhamLines							= VK_FALSE,
			.smoothLines							= VK_FALSE,
			.stippledRectangularLines				= VK_FALSE,
			.stippledBresenhamLines					= VK_FALSE,
			.stippledSmoothLines					= VK_FALSE,
			.vertexAttributeInstanceRateDivisor		= VK_FALSE,
			.vertexAttributeInstanceRateZeroDivisor = VK_FALSE,
			.indexTypeUint8							= VK_FALSE,
			.dynamicRenderingLocalRead				= VK_FALSE,
			.maintenance5							= VK_FALSE,
			.maintenance6							= VK_FALSE,
			.pipelineProtectedAccess				= VK_FALSE,
			.pipelineRobustness						= VK_FALSE,
			.hostImageCopy							= VK_FALSE,
			.pushDescriptor							= VK_FALSE,
	};
	VkPhysicalDeviceVulkan13Features vk13_features{};
	vk13_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
	vk13_features.pNext = &vk14_features;
	VkPhysicalDeviceVulkan12Features vk12_features{};
	vk12_features.sType							  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	vk12_features.pNext							  = &vk13_features;
	VkPhysicalDeviceFeatures2 supported_features2 = {
			.sType	  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
			.pNext	  = &vk12_features,
			.features = {},
	};
	// Query all supported features from a single pNext chain.
	ComputeExtensionFeatures supported_compute_features;
	supported_compute_features.prepend(supported_features2.pNext, true);
	vkGetPhysicalDeviceFeatures2(physical_device, &supported_features2);
	struct FeatureCheck {
		VkBool32 required;
		VkBool32 supported;
		const char *name;
	};
	for (auto const &[required, supported, name]: {
				 FeatureCheck{req.needs_image_gather_extended ? VK_TRUE : VK_FALSE,
							  supported_features2.features.shaderImageGatherExtended, "shaderImageGatherExtended"},
				 FeatureCheck{enabled_compute_features.core_builtins.shaderCoreBuiltins,
							  supported_compute_features.core_builtins.shaderCoreBuiltins, "shaderCoreBuiltins"},
				 FeatureCheck{enabled_compute_features.integer_functions.shaderIntegerFunctions2,
							  supported_compute_features.integer_functions.shaderIntegerFunctions2,
							  "shaderIntegerFunctions2"},
				 FeatureCheck{enabled_compute_features.matrix.cooperativeMatrixConversions,
							  supported_compute_features.matrix.cooperativeMatrixConversions,
							  "cooperativeMatrixConversions"},
				 FeatureCheck{enabled_compute_features.matrix.cooperativeMatrixReductions,
							  supported_compute_features.matrix.cooperativeMatrixReductions, "cooperativeMatrixReductions"},
				 FeatureCheck{enabled_compute_features.matrix.cooperativeMatrixPerElementOperations,
							  supported_compute_features.matrix.cooperativeMatrixPerElementOperations,
							  "cooperativeMatrixPerElementOperations"},
				 FeatureCheck{enabled_compute_features.matrix.cooperativeMatrixGetCoordinate,
							  supported_compute_features.matrix.cooperativeMatrixGetCoordinate,
							  "cooperativeMatrixGetCoordinate"},
				 FeatureCheck{enabled_compute_features.maintenance8.maintenance8,
							  supported_compute_features.maintenance8.maintenance8, "maintenance8"},
		 }) {
		if (required && !supported) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingComputeShaderFeature, name);
		}
	}
	if (req.uses_signed_remainder && supported_compute_features.maintenance8.maintenance8 == VK_TRUE &&
		device_supports_extension(physical_device, VK_KHR_MAINTENANCE_8_EXTENSION_NAME)) {
		request_extension(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
		enabled_compute_features.maintenance8.maintenance8 = VK_TRUE;
	}
	bool const push_descriptor_supported = has_vulkan_1_4 ? (vk14_features.pushDescriptor == VK_TRUE) : true;
	bool const shader_float_controls2_supported =
			has_vulkan_1_4 ? (vk14_features.shaderFloatControls2 == VK_TRUE)
						   : (shader_float_controls2_features.shaderFloatControls2 == VK_TRUE);
	bool const shader_expect_assume_supported = has_vulkan_1_4
														? (vk14_features.shaderExpectAssume == VK_TRUE)
														: (shader_expect_assume_features.shaderExpectAssume == VK_TRUE);
	bool const subgroup_rotate_supported	  = has_vulkan_1_4 ? (vk14_features.shaderSubgroupRotate == VK_TRUE)
															   : (subgroup_rotate_features.shaderSubgroupRotate == VK_TRUE);
	bool const subgroup_rotate_clustered_supported =
			has_vulkan_1_4 ? (vk14_features.shaderSubgroupRotateClustered == VK_TRUE)
						   : (subgroup_rotate_features.shaderSubgroupRotateClustered == VK_TRUE);

	if (cfg.binding_model == BindingModel::PushDescriptor && !push_descriptor_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeaturePushDescriptor);
	}

	if (cfg.binding_model == BindingModel::DescriptorHeap &&
		descriptor_heap_features.descriptorHeap != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureDescriptorHeap);
	}

	if (needs_untyped_pointers && untyped_ptr_features.shaderUntypedPointers != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderUntypedPointers);
	}

	if (req.needs_int64 && supported_features2.features.shaderInt64 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderInt64);
	}
	bool const shader_buffer_int64_atomics_supported =
			has_vulkan_1_2 ? (vk12_features.shaderBufferInt64Atomics == VK_TRUE)
							 : (shader_atomic_int64_features.shaderBufferInt64Atomics == VK_TRUE);
	bool const shader_shared_int64_atomics_supported =
			has_vulkan_1_2 ? (vk12_features.shaderSharedInt64Atomics == VK_TRUE)
							 : (shader_atomic_int64_features.shaderSharedInt64Atomics == VK_TRUE);
	bool const shader_subgroup_extended_types_supported =
			has_vulkan_1_2 ? (vk12_features.shaderSubgroupExtendedTypes == VK_TRUE)
							 : (shader_subgroup_extended_types_features.shaderSubgroupExtendedTypes == VK_TRUE);
	if (req.needs_shader_subgroup_extended_types && !shader_subgroup_extended_types_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSubgroupExtendedTypes);
	}
	if (req.needs_buffer_int64_atomics && !shader_buffer_int64_atomics_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderBufferInt64Atomics);
	}
	if (req.needs_shared_int64_atomics && !shader_shared_int64_atomics_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSharedInt64Atomics);
	}
	if (req.needs_int16 && supported_features2.features.shaderInt16 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderInt16);
	}
	if (req.needs_float64 && supported_features2.features.shaderFloat64 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFloat64);
	}
	if (req.needs_int8 && vk12_features.shaderInt8 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderInt8);
	}
	if (req.needs_float16 && vk12_features.shaderFloat16 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFloat16);
	}
	if (req.needs_shader_float_controls2 && !shader_float_controls2_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFloatControls2);
	}
	if (req.needs_shader_expect_assume && !shader_expect_assume_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderExpectAssume);
	}
	if (needs_subgroup_rotate && !subgroup_rotate_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSubgroupRotate);
	}
	if (needs_subgroup_rotate_clustered && !subgroup_rotate_clustered_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSubgroupRotateClustered);
	}
	if (req.needs_storage_buffer_8bit && vk12_features.storageBuffer8BitAccess != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureStorageBuffer8BitAccess);
	}
	if (req.needs_uniform_storage_buffer_8bit && vk12_features.uniformAndStorageBuffer8BitAccess != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureUniformAndStorageBuffer8BitAccess);
	}
	if (req.needs_storage_push_constant_8bit && vk12_features.storagePushConstant8 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureStoragePushConstant8);
	}
	if (req.needs_storage_buffer_16bit && storage16_features.storageBuffer16BitAccess != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureStorageBuffer16BitAccess);
	}
	if (req.needs_uniform_storage_buffer_16bit && storage16_features.uniformAndStorageBuffer16BitAccess != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureUniformAndStorageBuffer16BitAccess);
	}
	if (req.needs_storage_push_constant_16bit && storage16_features.storagePushConstant16 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureStoragePushConstant16);
	}
	if (req.needs_runtime_descriptor_array && vk12_features.runtimeDescriptorArray != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureRuntimeDescriptorArray);
	}
	if (req.needs_scalar_block_layout && vk12_features.scalarBlockLayout != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureScalarBlockLayout);
	}
	if (req.needs_vulkan_memory_model && vk12_features.vulkanMemoryModel != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureVulkanMemoryModel);
	}
	if (req.needs_vulkan_memory_model_device_scope && vk12_features.vulkanMemoryModelDeviceScope != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureVulkanMemoryModelDeviceScope);
	}
	if (req.needs_uniform_buffer_array_nonuniform &&
		vk12_features.shaderUniformBufferArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderUniformBufferArrayNonUniformIndexing);
	}
	if (req.needs_sampled_image_array_nonuniform &&
		vk12_features.shaderSampledImageArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSampledImageArrayNonUniformIndexing);
	}
	if (req.needs_storage_buffer_array_nonuniform &&
		vk12_features.shaderStorageBufferArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderStorageBufferArrayNonUniformIndexing);
	}
	if (req.needs_storage_image_array_nonuniform &&
		vk12_features.shaderStorageImageArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderStorageImageArrayNonUniformIndexing);
	}
	if (req.needs_input_attachment_array_nonuniform &&
		vk12_features.shaderInputAttachmentArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderInputAttachmentArrayNonUniformIndexing);
	}
	if (req.needs_uniform_texel_buffer_array_dynamic &&
		vk12_features.shaderUniformTexelBufferArrayDynamicIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderUniformTexelBufferArrayDynamicIndexing);
	}
	if (req.needs_storage_texel_buffer_array_dynamic &&
		vk12_features.shaderStorageTexelBufferArrayDynamicIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderStorageTexelBufferArrayDynamicIndexing);
	}
	if (req.needs_uniform_texel_buffer_array_nonuniform &&
		vk12_features.shaderUniformTexelBufferArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderUniformTexelBufferArrayNonUniformIndexing);
	}
	if (req.needs_storage_texel_buffer_array_nonuniform &&
		vk12_features.shaderStorageTexelBufferArrayNonUniformIndexing != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderStorageTexelBufferArrayNonUniformIndexing);
	}
	if (req.needs_physical_storage_buffer_addresses && vk12_features.bufferDeviceAddress != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureBufferDeviceAddress);
	}

	if ((subgroup_props.supportedOperations & req.required_subgroup_ops) != req.required_subgroup_ops) {
		uint32_t const	  missing = req.required_subgroup_ops & ~subgroup_props.supportedOperations;
		std::string const detail  = fmt::format("required=0x{:x}, supported=0x{:x}, missing=0x{:x}",
												req.required_subgroup_ops, subgroup_props.supportedOperations, missing);
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureSubgroupOpsMask, detail);
	}
	if (needs_subgroup_size_control && subgroup_size_control_features.subgroupSizeControl != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureSubgroupSizeControl);
	}
	if (cfg.require_full_subgroups && subgroup_size_control_features.computeFullSubgroups != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureComputeFullSubgroups);
	}
	if (cfg.required_subgroup_size > 0) {
		if (cfg.required_subgroup_size < subgroup_size_props.minSubgroupSize ||
			cfg.required_subgroup_size > subgroup_size_props.maxSubgroupSize) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::RequestedSubgroupSizeOutOfRange);
		}
		if ((subgroup_size_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::RequestedSubgroupSizeStageUnsupported);
		}
	}

	if (req.uses_shader_clock) {
		if (req.needs_shader_device_clock && shader_clock_features.shaderDeviceClock != VK_TRUE) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingFeatureShaderDeviceClock);
		}
		if (req.needs_shader_subgroup_clock && shader_clock_features.shaderSubgroupClock != VK_TRUE) {
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::MissingFeatureShaderSubgroupClock);
		}
	}

	if (req.uses_cooperative_matrix && cooperative_matrix_features.cooperativeMatrix != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureCooperativeMatrix);
	}
	if (req.needs_bfloat16_type && bfloat16_features.shaderBFloat16Type != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderBFloat16Type);
	}
	if (req.needs_bfloat16_dot_product && bfloat16_features.shaderBFloat16DotProduct != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderBFloat16DotProduct);
	}
	if (req.needs_bfloat16_cooperative_matrix && bfloat16_features.shaderBFloat16CooperativeMatrix != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderBFloat16CooperativeMatrix);
	}
	if (req.needs_integer_dot_product && integer_dot_product_features.shaderIntegerDotProduct != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderIntegerDotProduct);
	}
	if (req.needs_ray_query && accel_struct_features.accelerationStructure != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureAccelerationStructure);
	}
	if (req.needs_ray_query && ray_query_features.rayQuery != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureRayQuery);
	}
	if (req.needs_ray_tracing_maintenance1 &&
		ray_tracing_maintenance1_features.rayTracingMaintenance1 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureRayTracingMaintenance1);
	}
	if (req.needs_ray_query_position_fetch &&
		ray_tracing_position_fetch_features.rayTracingPositionFetch != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureRayTracingPositionFetch);
	}
	if (req.needs_shader_float8 && shader_float8_features.shaderFloat8 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFloat8);
	}
	if (req.needs_shader_float8_cooperative_matrix &&
		shader_float8_features.shaderFloat8CooperativeMatrix != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFloat8CooperativeMatrix);
	}
	if (req.needs_compute_derivative_group_quads && compute_derivatives_features.computeDerivativeGroupQuads != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureComputeDerivativeGroupQuads);
	}
	if (req.needs_compute_derivative_group_linear &&
		compute_derivatives_features.computeDerivativeGroupLinear != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureComputeDerivativeGroupLinear);
	}
	if (req.needs_shader_maximal_reconvergence &&
		maximal_reconvergence_features.shaderMaximalReconvergence != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderMaximalReconvergence);
	}
	if (req.needs_shader_quad_control && quad_control_features.shaderQuadControl != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderQuadControl);
	}
	if (req.needs_shader_subgroup_uniform_control_flow &&
		subgroup_uniform_control_flow_features.shaderSubgroupUniformControlFlow != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSubgroupUniformControlFlow);
	}
	bool const zero_init_workgroup_supported =
			has_vulkan_1_3 ? (vk13_features.shaderZeroInitializeWorkgroupMemory == VK_TRUE)
						   : (zero_init_workgroup_features.shaderZeroInitializeWorkgroupMemory == VK_TRUE);
	if (req.needs_zero_initialize_workgroup_memory && !zero_init_workgroup_supported) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderZeroInitializeWorkgroupMemory);
	}
	if (req.needs_variable_pointers_storage_buffer &&
		variable_pointers_features.variablePointersStorageBuffer != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureVariablePointersStorageBuffer);
	}
	if (req.needs_variable_pointers && variable_pointers_features.variablePointers != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureVariablePointers);
	}
	if (req.needs_workgroup_memory_explicit_layout &&
		workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayout != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureWorkgroupMemoryExplicitLayout);
	}
	if (req.needs_workgroup_memory_explicit_layout_scalar &&
		workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayoutScalarBlockLayout != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureWorkgroupMemoryExplicitLayoutScalarBlockLayout);
	}
	if (req.needs_workgroup_memory_explicit_layout_8bit &&
		workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayout8BitAccess != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureWorkgroupMemoryExplicitLayout8BitAccess);
	}
	if (req.needs_workgroup_memory_explicit_layout_16bit &&
		workgroup_memory_explicit_layout_features.workgroupMemoryExplicitLayout16BitAccess != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureWorkgroupMemoryExplicitLayout16BitAccess);
	}
	if (needs_shader_constant_data && shader_constant_data_features.shaderConstantData != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderConstantData);
	}
	if (req.needs_shader_replicated_composites &&
		replicated_composites_features.shaderReplicatedComposites != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderReplicatedComposites);
	}
	if (req.needs_shader_relaxed_extended_instruction &&
		relaxed_extended_instruction_features.shaderRelaxedExtendedInstruction != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderRelaxedExtendedInstruction);
	}
	if (req.needs_shader_fma_float16 && shader_fma_features.shaderFmaFloat16 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFmaFloat16);
	}
	if (req.needs_shader_fma_float32 && shader_fma_features.shaderFmaFloat32 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFmaFloat32);
	}
	if (req.needs_shader_fma_float64 && shader_fma_features.shaderFmaFloat64 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFmaFloat64);
	}
	if (req.uses_shader_fma && !req.needs_shader_fma_float16 && !req.needs_shader_fma_float32 &&
		!req.needs_shader_fma_float64 && shader_fma_features.shaderFmaFloat16 != VK_TRUE &&
		shader_fma_features.shaderFmaFloat32 != VK_TRUE && shader_fma_features.shaderFmaFloat64 != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFmaFloat32);
	}
	if (req.needs_shader_abort && shader_abort_features.shaderAbort != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderAbort);
	}
	if (req.needs_shader_split_barrier && split_barrier_features.shaderSplitBarrier != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderSplitBarrier);
	}
#define REQUIRE_ATOMIC_FLOAT_FEATURE(requirement, member)                                                            \
	if ((requirement) && atomic_float_features.member != VK_TRUE) {                                                   \
		vkDestroyInstance(instance, nullptr);                                                                         \
		return runtime_fail(RuntimeFailure::MissingFeatureShaderAtomicFloat, #member);                                \
	}
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_buffer_float32_atomics, shaderBufferFloat32Atomics)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_buffer_float32_atomic_add, shaderBufferFloat32AtomicAdd)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_buffer_float64_atomics, shaderBufferFloat64Atomics)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_buffer_float64_atomic_add, shaderBufferFloat64AtomicAdd)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_shared_float32_atomics, shaderSharedFloat32Atomics)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_shared_float32_atomic_add, shaderSharedFloat32AtomicAdd)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_shared_float64_atomics, shaderSharedFloat64Atomics)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_shared_float64_atomic_add, shaderSharedFloat64AtomicAdd)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_image_float32_atomics, shaderImageFloat32Atomics)
	REQUIRE_ATOMIC_FLOAT_FEATURE(req.needs_image_float32_atomic_add, shaderImageFloat32AtomicAdd)
#undef REQUIRE_ATOMIC_FLOAT_FEATURE
#define REQUIRE_ATOMIC_FLOAT2_FEATURE(requirement, member)                                                          \
	if ((requirement) && atomic_float2_features.member != VK_TRUE) {                                                  \
		vkDestroyInstance(instance, nullptr);                                                                         \
		return runtime_fail(RuntimeFailure::MissingFeatureShaderAtomicFloat2, #member);                               \
	}
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_buffer_float16_atomic_add, shaderBufferFloat16AtomicAdd)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_shared_float16_atomic_add, shaderSharedFloat16AtomicAdd)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_buffer_float16_atomic_min_max, shaderBufferFloat16AtomicMinMax)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_buffer_float32_atomic_min_max, shaderBufferFloat32AtomicMinMax)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_buffer_float64_atomic_min_max, shaderBufferFloat64AtomicMinMax)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_shared_float16_atomic_min_max, shaderSharedFloat16AtomicMinMax)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_shared_float32_atomic_min_max, shaderSharedFloat32AtomicMinMax)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_shared_float64_atomic_min_max, shaderSharedFloat64AtomicMinMax)
	REQUIRE_ATOMIC_FLOAT2_FEATURE(req.needs_image_float32_atomic_min_max, shaderImageFloat32AtomicMinMax)
#undef REQUIRE_ATOMIC_FLOAT2_FEATURE
	if (req.needs_shader_float16_vector_atomics &&
		atomic_float16_vector_features.shaderFloat16VectorAtomics != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderFloat16VectorAtomics);
	}
	if (req.needs_shader_image_int64_atomics && image_atomic_int64_features.shaderImageInt64Atomics != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderImageInt64Atomics);
	}
	if (req.needs_shader_uniform_buffer_unsized_array &&
		uniform_buffer_unsized_array_features.shaderUniformBufferUnsizedArray != VK_TRUE) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::MissingFeatureShaderUniformBufferUnsizedArray);
	}

	VkPhysicalDeviceVulkan12Features vk12_enable = {
			.sType										  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
			.pNext										  = nullptr,
			.samplerMirrorClampToEdge					  = VK_FALSE,
			.drawIndirectCount							  = VK_FALSE,
			.storageBuffer8BitAccess					  = req.needs_storage_buffer_8bit ? VK_TRUE : VK_FALSE,
			.uniformAndStorageBuffer8BitAccess			  = req.needs_uniform_storage_buffer_8bit ? VK_TRUE : VK_FALSE,
			.storagePushConstant8						  = req.needs_storage_push_constant_8bit ? VK_TRUE : VK_FALSE,
			.shaderBufferInt64Atomics = req.needs_buffer_int64_atomics ? VK_TRUE : VK_FALSE,
			.shaderSharedInt64Atomics = req.needs_shared_int64_atomics ? VK_TRUE : VK_FALSE,
			.shaderFloat16								  = req.needs_float16 ? VK_TRUE : VK_FALSE,
			.shaderInt8									  = req.needs_int8 ? VK_TRUE : VK_FALSE,
			.descriptorIndexing							  = VK_FALSE,
			.shaderInputAttachmentArrayDynamicIndexing	  = VK_FALSE,
			.shaderUniformTexelBufferArrayDynamicIndexing =
					req.needs_uniform_texel_buffer_array_dynamic ? VK_TRUE : VK_FALSE,
			.shaderStorageTexelBufferArrayDynamicIndexing =
					req.needs_storage_texel_buffer_array_dynamic ? VK_TRUE : VK_FALSE,
			.shaderUniformBufferArrayNonUniformIndexing =
					req.needs_uniform_buffer_array_nonuniform ? VK_TRUE : VK_FALSE,
			.shaderSampledImageArrayNonUniformIndexing = req.needs_sampled_image_array_nonuniform ? VK_TRUE : VK_FALSE,
			.shaderStorageBufferArrayNonUniformIndexing =
					req.needs_storage_buffer_array_nonuniform ? VK_TRUE : VK_FALSE,
			.shaderStorageImageArrayNonUniformIndexing = req.needs_storage_image_array_nonuniform ? VK_TRUE : VK_FALSE,
			.shaderInputAttachmentArrayNonUniformIndexing =
					req.needs_input_attachment_array_nonuniform ? VK_TRUE : VK_FALSE,
			.shaderUniformTexelBufferArrayNonUniformIndexing =
					req.needs_uniform_texel_buffer_array_nonuniform ? VK_TRUE : VK_FALSE,
			.shaderStorageTexelBufferArrayNonUniformIndexing =
					req.needs_storage_texel_buffer_array_nonuniform ? VK_TRUE : VK_FALSE,
			.descriptorBindingUniformBufferUpdateAfterBind		= VK_FALSE,
			.descriptorBindingSampledImageUpdateAfterBind		= VK_FALSE,
			.descriptorBindingStorageImageUpdateAfterBind		= VK_FALSE,
			.descriptorBindingStorageBufferUpdateAfterBind		= VK_FALSE,
			.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_FALSE,
			.descriptorBindingStorageTexelBufferUpdateAfterBind = VK_FALSE,
			.descriptorBindingUpdateUnusedWhilePending			= VK_FALSE,
			.descriptorBindingPartiallyBound					= VK_FALSE,
			.descriptorBindingVariableDescriptorCount			= VK_FALSE,
			.runtimeDescriptorArray			  = req.needs_runtime_descriptor_array ? VK_TRUE : VK_FALSE,
			.samplerFilterMinmax			  = VK_FALSE,
			.scalarBlockLayout = req.needs_scalar_block_layout ? VK_TRUE : VK_FALSE,
			.imagelessFramebuffer			  = VK_FALSE,
			.uniformBufferStandardLayout	  = VK_FALSE,
			.shaderSubgroupExtendedTypes = req.needs_shader_subgroup_extended_types ? VK_TRUE : VK_FALSE,
			.separateDepthStencilLayouts	  = VK_FALSE,
			.hostQueryReset					  = VK_FALSE,
			.timelineSemaphore				  = VK_FALSE,
			.bufferDeviceAddress			  = needs_bda ? VK_TRUE : VK_FALSE,
			.bufferDeviceAddressCaptureReplay = VK_FALSE,
			.bufferDeviceAddressMultiDevice	  = VK_FALSE,
			.vulkanMemoryModel				  = req.needs_vulkan_memory_model ? VK_TRUE : VK_FALSE,
			.vulkanMemoryModelDeviceScope	  = req.needs_vulkan_memory_model_device_scope ? VK_TRUE : VK_FALSE,
			.vulkanMemoryModelAvailabilityVisibilityChains = VK_FALSE,
			.shaderOutputViewportIndex					   = VK_FALSE,
			.shaderOutputLayer							   = VK_FALSE,
			.subgroupBroadcastDynamicId					   = VK_FALSE,
	};

	VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untyped_ptr_enable = {
			.sType				   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
			.pNext				   = nullptr,
			.shaderUntypedPointers = needs_untyped_pointers ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDevice16BitStorageFeatures storage16_enable = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
			.pNext								= nullptr,
			.storageBuffer16BitAccess			= req.needs_storage_buffer_16bit ? VK_TRUE : VK_FALSE,
			.uniformAndStorageBuffer16BitAccess = req.needs_uniform_storage_buffer_16bit ? VK_TRUE : VK_FALSE,
			.storagePushConstant16				= req.needs_storage_push_constant_16bit ? VK_TRUE : VK_FALSE,
			.storageInputOutput16				= VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicInt64Features shader_atomic_int64_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
			.pNext = nullptr,
			.shaderBufferInt64Atomics = req.needs_buffer_int64_atomics ? VK_TRUE : VK_FALSE,
			.shaderSharedInt64Atomics = req.needs_shared_int64_atomics ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures shader_subgroup_extended_types_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
			.pNext = nullptr,
			.shaderSubgroupExtendedTypes = req.needs_shader_subgroup_extended_types ? VK_TRUE : VK_FALSE,
	};

	VkPhysicalDeviceShaderClockFeaturesKHR shader_clock_enable = {
			.sType				 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
			.pNext				 = nullptr,
			.shaderSubgroupClock = req.needs_shader_subgroup_clock ? VK_TRUE : VK_FALSE,
			.shaderDeviceClock	 = req.needs_shader_device_clock ? VK_TRUE : VK_FALSE,
	};

	VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative_matrix_enable = {
			.sType								 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
			.pNext								 = nullptr,
			.cooperativeMatrix					 = req.uses_cooperative_matrix ? VK_TRUE : VK_FALSE,
			.cooperativeMatrixRobustBufferAccess = VK_FALSE,
	};
	VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat16_enable = {
			.sType							 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
			.pNext							 = nullptr,
			.shaderBFloat16Type				 = req.needs_bfloat16_type ? VK_TRUE : VK_FALSE,
			.shaderBFloat16DotProduct		 = req.needs_bfloat16_dot_product ? VK_TRUE : VK_FALSE,
			.shaderBFloat16CooperativeMatrix = req.needs_bfloat16_cooperative_matrix ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderIntegerDotProductFeatures integer_dot_product_enable = {
			.sType					 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
			.pNext					 = nullptr,
			.shaderIntegerDotProduct = req.needs_integer_dot_product ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceAccelerationStructureFeaturesKHR accel_struct_enable = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
			.pNext								= nullptr,
			.accelerationStructure				= req.needs_ray_query ? VK_TRUE : VK_FALSE,
			.accelerationStructureCaptureReplay = VK_FALSE,
			.accelerationStructureIndirectBuild = VK_FALSE,
			.accelerationStructureHostCommands	= VK_FALSE,
			.descriptorBindingAccelerationStructureUpdateAfterBind = VK_FALSE,
	};
	VkPhysicalDeviceRayQueryFeaturesKHR ray_query_enable = {
			.sType	  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
			.pNext	  = nullptr,
			.rayQuery = req.needs_ray_query ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_size_control_enable = {
			.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
			.pNext				  = nullptr,
			.subgroupSizeControl  = needs_subgroup_size_control ? VK_TRUE : VK_FALSE,
			.computeFullSubgroups = cfg.require_full_subgroups ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupRotateFeatures subgroup_rotate_enable = {
			.sType						   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES,
			.pNext						   = nullptr,
			.shaderSubgroupRotate		   = needs_subgroup_rotate ? VK_TRUE : VK_FALSE,
			.shaderSubgroupRotateClustered = needs_subgroup_rotate_clustered ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderFloatControls2Features shader_float_controls2_enable = {
			.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES,
			.pNext				  = nullptr,
			.shaderFloatControls2 = req.needs_shader_float_controls2 ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderExpectAssumeFeatures shader_expect_assume_enable = {
			.sType				= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES,
			.pNext				= nullptr,
			.shaderExpectAssume = req.needs_shader_expect_assume ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR compute_derivatives_enable = {
			.sType						 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
			.pNext						 = nullptr,
			.computeDerivativeGroupQuads = req.needs_compute_derivative_group_quads ? VK_TRUE : VK_FALSE,
			.computeDerivativeGroupLinear = req.needs_compute_derivative_group_linear ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maximal_reconvergence_enable = {
			.sType					   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
			.pNext					   = nullptr,
			.shaderMaximalReconvergence = req.needs_shader_maximal_reconvergence ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderQuadControlFeaturesKHR quad_control_enable = {
			.sType			   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR,
			.pNext			   = nullptr,
			.shaderQuadControl = req.needs_shader_quad_control ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR subgroup_uniform_control_flow_enable = {
			.sType							  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR,
			.pNext							  = nullptr,
			.shaderSubgroupUniformControlFlow =
					req.needs_shader_subgroup_uniform_control_flow ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures zero_init_workgroup_enable = {
			.sType								= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
			.pNext								= nullptr,
			.shaderZeroInitializeWorkgroupMemory =
					req.needs_zero_initialize_workgroup_memory ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceVariablePointersFeatures variable_pointers_enable = {
			.sType						   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
			.pNext						   = nullptr,
			.variablePointersStorageBuffer = req.needs_variable_pointers_storage_buffer ? VK_TRUE : VK_FALSE,
			.variablePointers			   = req.needs_variable_pointers ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR workgroup_memory_explicit_layout_enable = {
			.sType									   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
			.pNext									   = nullptr,
			.workgroupMemoryExplicitLayout			   =
					req.needs_workgroup_memory_explicit_layout ? VK_TRUE : VK_FALSE,
			.workgroupMemoryExplicitLayoutScalarBlockLayout =
					req.needs_workgroup_memory_explicit_layout_scalar ? VK_TRUE : VK_FALSE,
			.workgroupMemoryExplicitLayout8BitAccess =
					req.needs_workgroup_memory_explicit_layout_8bit ? VK_TRUE : VK_FALSE,
			.workgroupMemoryExplicitLayout16BitAccess =
					req.needs_workgroup_memory_explicit_layout_16bit ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderConstantDataFeaturesKHR shader_constant_data_enable = {
			.sType			   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CONSTANT_DATA_FEATURES_KHR,
			.pNext			   = nullptr,
			.shaderConstantData = needs_shader_constant_data ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated_composites_enable = {
			.sType					   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
			.pNext					   = nullptr,
			.shaderReplicatedComposites = req.needs_shader_replicated_composites ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR relaxed_extended_instruction_enable = {
			.sType							 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR,
			.pNext							 = nullptr,
			.shaderRelaxedExtendedInstruction =
					req.needs_shader_relaxed_extended_instruction ? VK_TRUE : VK_FALSE,
	};
	bool const shader_fma_has_exact_width =
			req.needs_shader_fma_float16 || req.needs_shader_fma_float32 || req.needs_shader_fma_float64;
	VkPhysicalDeviceShaderFmaFeaturesKHR shader_fma_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR,
			.pNext = nullptr,
			.shaderFmaFloat16 =
					(req.needs_shader_fma_float16 ||
					 (req.uses_shader_fma && !shader_fma_has_exact_width &&
					  shader_fma_features.shaderFmaFloat16 == VK_TRUE))
							? VK_TRUE
							: VK_FALSE,
			.shaderFmaFloat32 =
					(req.needs_shader_fma_float32 ||
					 (req.uses_shader_fma && !shader_fma_has_exact_width &&
					  shader_fma_features.shaderFmaFloat32 == VK_TRUE))
							? VK_TRUE
							: VK_FALSE,
			.shaderFmaFloat64 =
					(req.needs_shader_fma_float64 ||
					 (req.uses_shader_fma && !shader_fma_has_exact_width &&
					  shader_fma_features.shaderFmaFloat64 == VK_TRUE))
							? VK_TRUE
							: VK_FALSE,
	};
	VkPhysicalDeviceShaderAbortFeaturesKHR shader_abort_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ABORT_FEATURES_KHR,
			.pNext = nullptr,
			.shaderAbort = req.needs_shader_abort ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderSplitBarrierFeaturesEXT split_barrier_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_FEATURES_EXT,
			.pNext = nullptr,
			.shaderSplitBarrier = req.needs_shader_split_barrier ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
			.pNext = nullptr,
			.shaderBufferFloat32Atomics = req.needs_buffer_float32_atomics ? VK_TRUE : VK_FALSE,
			.shaderBufferFloat32AtomicAdd = req.needs_buffer_float32_atomic_add ? VK_TRUE : VK_FALSE,
			.shaderBufferFloat64Atomics = req.needs_buffer_float64_atomics ? VK_TRUE : VK_FALSE,
			.shaderBufferFloat64AtomicAdd = req.needs_buffer_float64_atomic_add ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat32Atomics = req.needs_shared_float32_atomics ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat32AtomicAdd = req.needs_shared_float32_atomic_add ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat64Atomics = req.needs_shared_float64_atomics ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat64AtomicAdd = req.needs_shared_float64_atomic_add ? VK_TRUE : VK_FALSE,
			.shaderImageFloat32Atomics = req.needs_image_float32_atomics ? VK_TRUE : VK_FALSE,
			.shaderImageFloat32AtomicAdd = req.needs_image_float32_atomic_add ? VK_TRUE : VK_FALSE,
			.sparseImageFloat32Atomics = VK_FALSE,
			.sparseImageFloat32AtomicAdd = VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic_float2_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT,
			.pNext = nullptr,
			.shaderBufferFloat16Atomics = VK_FALSE,
			.shaderBufferFloat16AtomicAdd = req.needs_buffer_float16_atomic_add ? VK_TRUE : VK_FALSE,
			.shaderBufferFloat16AtomicMinMax = req.needs_buffer_float16_atomic_min_max ? VK_TRUE : VK_FALSE,
			.shaderBufferFloat32AtomicMinMax = req.needs_buffer_float32_atomic_min_max ? VK_TRUE : VK_FALSE,
			.shaderBufferFloat64AtomicMinMax = req.needs_buffer_float64_atomic_min_max ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat16Atomics = VK_FALSE,
			.shaderSharedFloat16AtomicAdd = req.needs_shared_float16_atomic_add ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat16AtomicMinMax = req.needs_shared_float16_atomic_min_max ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat32AtomicMinMax = req.needs_shared_float32_atomic_min_max ? VK_TRUE : VK_FALSE,
			.shaderSharedFloat64AtomicMinMax = req.needs_shared_float64_atomic_min_max ? VK_TRUE : VK_FALSE,
			.shaderImageFloat32AtomicMinMax = req.needs_image_float32_atomic_min_max ? VK_TRUE : VK_FALSE,
			.sparseImageFloat32AtomicMinMax = VK_FALSE,
	};
	VkPhysicalDeviceShaderFloat8FeaturesEXT shader_float8_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
			.pNext = nullptr,
			.shaderFloat8 = req.needs_shader_float8 ? VK_TRUE : VK_FALSE,
			.shaderFloat8CooperativeMatrix = req.needs_shader_float8_cooperative_matrix ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR ray_tracing_maintenance1_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
			.pNext = nullptr,
			.rayTracingMaintenance1 = req.needs_ray_tracing_maintenance1 ? VK_TRUE : VK_FALSE,
			.rayTracingPipelineTraceRaysIndirect2 = VK_FALSE,
	};
	VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR ray_tracing_position_fetch_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
			.pNext = nullptr,
			.rayTracingPositionFetch = req.needs_ray_query_position_fetch ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderAtomicFloat16VectorFeaturesNV atomic_float16_vector_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT16_VECTOR_FEATURES_NV,
			.pNext = nullptr,
			.shaderFloat16VectorAtomics = req.needs_shader_float16_vector_atomics ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
			.pNext = nullptr,
			.shaderImageInt64Atomics = req.needs_shader_image_int64_atomics ? VK_TRUE : VK_FALSE,
			.sparseImageInt64Atomics = VK_FALSE,
	};
	VkPhysicalDeviceShaderUniformBufferUnsizedArrayFeaturesEXT uniform_buffer_unsized_array_enable = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_FEATURES_EXT,
			.pNext = nullptr,
			.shaderUniformBufferUnsizedArray =
					req.needs_shader_uniform_buffer_unsized_array ? VK_TRUE : VK_FALSE,
	};
	VkPhysicalDeviceVulkan13Features vk13_enable{};
	vk13_enable.sType							 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
	vk13_enable.shaderZeroInitializeWorkgroupMemory =
			req.needs_zero_initialize_workgroup_memory ? VK_TRUE : VK_FALSE;
	VkPhysicalDeviceVulkan14Features vk14_enable = {
			.sType									= VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
			.pNext									= nullptr,
			.globalPriorityQuery					= VK_FALSE,
			.shaderSubgroupRotate					= needs_subgroup_rotate ? VK_TRUE : VK_FALSE,
			.shaderSubgroupRotateClustered			= needs_subgroup_rotate_clustered ? VK_TRUE : VK_FALSE,
			.shaderFloatControls2					= req.needs_shader_float_controls2 ? VK_TRUE : VK_FALSE,
			.shaderExpectAssume						= req.needs_shader_expect_assume ? VK_TRUE : VK_FALSE,
			.rectangularLines						= VK_FALSE,
			.bresenhamLines							= VK_FALSE,
			.smoothLines							= VK_FALSE,
			.stippledRectangularLines				= VK_FALSE,
			.stippledBresenhamLines					= VK_FALSE,
			.stippledSmoothLines					= VK_FALSE,
			.vertexAttributeInstanceRateDivisor		= VK_FALSE,
			.vertexAttributeInstanceRateZeroDivisor = VK_FALSE,
			.indexTypeUint8							= VK_FALSE,
			.dynamicRenderingLocalRead				= VK_FALSE,
			.maintenance5							= VK_FALSE,
			.maintenance6							= VK_FALSE,
			.pipelineProtectedAccess				= VK_FALSE,
			.pipelineRobustness						= VK_FALSE,
			.hostImageCopy							= VK_FALSE,
			.pushDescriptor = cfg.binding_model == BindingModel::PushDescriptor ? VK_TRUE : VK_FALSE,
	};

	VkPhysicalDeviceFeatures const enabled_features = {
			.robustBufferAccess						 = VK_FALSE,
			.fullDrawIndexUint32					 = VK_FALSE,
			.imageCubeArray							 = VK_FALSE,
			.independentBlend						 = VK_FALSE,
			.geometryShader							 = VK_FALSE,
			.tessellationShader						 = VK_FALSE,
			.sampleRateShading						 = VK_FALSE,
			.dualSrcBlend							 = VK_FALSE,
			.logicOp								 = VK_FALSE,
			.multiDrawIndirect						 = VK_FALSE,
			.drawIndirectFirstInstance				 = VK_FALSE,
			.depthClamp								 = VK_FALSE,
			.depthBiasClamp							 = VK_FALSE,
			.fillModeNonSolid						 = VK_FALSE,
			.depthBounds							 = VK_FALSE,
			.wideLines								 = VK_FALSE,
			.largePoints							 = VK_FALSE,
			.alphaToOne								 = VK_FALSE,
			.multiViewport							 = VK_FALSE,
			.samplerAnisotropy						 = VK_FALSE,
			.textureCompressionETC2					 = VK_FALSE,
			.textureCompressionASTC_LDR				 = VK_FALSE,
			.textureCompressionBC					 = VK_FALSE,
			.occlusionQueryPrecise					 = VK_FALSE,
			.pipelineStatisticsQuery				 = VK_FALSE,
			.vertexPipelineStoresAndAtomics			 = VK_FALSE,
			.fragmentStoresAndAtomics				 = VK_FALSE,
			.shaderTessellationAndGeometryPointSize	 = VK_FALSE,
			.shaderImageGatherExtended				 = req.needs_image_gather_extended ? VK_TRUE : VK_FALSE,
			.shaderStorageImageExtendedFormats		 = VK_FALSE,
			.shaderStorageImageMultisample			 = VK_FALSE,
			.shaderStorageImageReadWithoutFormat	 = VK_FALSE,
			.shaderStorageImageWriteWithoutFormat	 = VK_FALSE,
			.shaderUniformBufferArrayDynamicIndexing = VK_FALSE,
			.shaderSampledImageArrayDynamicIndexing	 = VK_FALSE,
			.shaderStorageBufferArrayDynamicIndexing = VK_FALSE,
			.shaderStorageImageArrayDynamicIndexing	 = VK_FALSE,
			.shaderClipDistance						 = VK_FALSE,
			.shaderCullDistance						 = VK_FALSE,
			.shaderFloat64							 = req.needs_float64 ? VK_TRUE : VK_FALSE,
			.shaderInt64							 = req.needs_int64 ? VK_TRUE : VK_FALSE,
			.shaderInt16							 = req.needs_int16 ? VK_TRUE : VK_FALSE,
			.shaderResourceResidency				 = VK_FALSE,
			.shaderResourceMinLod					 = VK_FALSE,
			.sparseBinding							 = VK_FALSE,
			.sparseResidencyBuffer					 = VK_FALSE,
			.sparseResidencyImage2D					 = VK_FALSE,
			.sparseResidencyImage3D					 = VK_FALSE,
			.sparseResidency2Samples				 = VK_FALSE,
			.sparseResidency4Samples				 = VK_FALSE,
			.sparseResidency8Samples				 = VK_FALSE,
			.sparseResidency16Samples				 = VK_FALSE,
			.sparseResidencyAliased					 = VK_FALSE,
			.variableMultisampleRate				 = VK_FALSE,
			.inheritedQueries						 = VK_FALSE,
	};
	device_ci.pEnabledFeatures = &enabled_features;

	VkPhysicalDeviceBufferDeviceAddressFeatures bda_features = {
			.sType							  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
			.pNext							  = nullptr,
			.bufferDeviceAddress			  = needs_bda ? VK_TRUE : VK_FALSE,
			.bufferDeviceAddressCaptureReplay = VK_FALSE,
			.bufferDeviceAddressMultiDevice	  = VK_FALSE,
	};
	VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap_enable = {
			.sType						  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT,
			.pNext						  = nullptr,
			.descriptorHeap				  = VK_TRUE,
			.descriptorHeapCaptureReplay = VK_FALSE,
	};

	void *feature_chain = nullptr;
	auto  push_feature	= [&](auto *feature_struct) {
		  auto *base	= reinterpret_cast<VkBaseOutStructure *>(feature_struct);
		  base->pNext	= static_cast<VkBaseOutStructure *>(feature_chain);
		  feature_chain = base;
	};

	if (supports_pipeline_exec) { push_feature(&pipeline_exec_features); }
	if (cfg.binding_model == BindingModel::DescriptorBuffer) { push_feature(&descriptor_buffer_features); }
	bool use_vk12_enable = vk12_enable.shaderInt8 == VK_TRUE || vk12_enable.shaderFloat16 == VK_TRUE ||
						   (has_vulkan_1_2 && (vk12_enable.shaderBufferInt64Atomics == VK_TRUE ||
											  vk12_enable.shaderSharedInt64Atomics == VK_TRUE)) ||
						   (has_vulkan_1_2 && vk12_enable.shaderSubgroupExtendedTypes == VK_TRUE) ||
						   vk12_enable.storageBuffer8BitAccess == VK_TRUE ||
						   vk12_enable.uniformAndStorageBuffer8BitAccess == VK_TRUE ||
						   vk12_enable.storagePushConstant8 == VK_TRUE ||
						   vk12_enable.runtimeDescriptorArray == VK_TRUE || vk12_enable.vulkanMemoryModel == VK_TRUE ||
						   vk12_enable.scalarBlockLayout == VK_TRUE ||
						   vk12_enable.vulkanMemoryModelDeviceScope == VK_TRUE ||
						   vk12_enable.shaderUniformBufferArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.shaderSampledImageArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.shaderStorageBufferArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.shaderStorageImageArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.shaderInputAttachmentArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.shaderUniformTexelBufferArrayDynamicIndexing == VK_TRUE ||
						   vk12_enable.shaderStorageTexelBufferArrayDynamicIndexing == VK_TRUE ||
						   vk12_enable.shaderUniformTexelBufferArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.shaderStorageTexelBufferArrayNonUniformIndexing == VK_TRUE ||
						   vk12_enable.bufferDeviceAddress == VK_TRUE;
	bool const use_storage16_enable = storage16_enable.storageBuffer16BitAccess == VK_TRUE ||
									  storage16_enable.uniformAndStorageBuffer16BitAccess == VK_TRUE ||
									  storage16_enable.storagePushConstant16 == VK_TRUE;
	bool const use_vk14_enable = vk14_enable.shaderSubgroupRotate == VK_TRUE ||
								 vk14_enable.shaderSubgroupRotateClustered == VK_TRUE ||
								 vk14_enable.shaderFloatControls2 == VK_TRUE ||
								 vk14_enable.shaderExpectAssume == VK_TRUE || vk14_enable.pushDescriptor == VK_TRUE;
	bool const use_shader_expect_assume_enable	 = shader_expect_assume_enable.shaderExpectAssume == VK_TRUE;
	bool const use_shader_float_controls2_enable = shader_float_controls2_enable.shaderFloatControls2 == VK_TRUE;
	bool const use_subgroup_rotate_enable		 = subgroup_rotate_enable.shaderSubgroupRotate == VK_TRUE ||
											subgroup_rotate_enable.shaderSubgroupRotateClustered == VK_TRUE;
	bool const use_compute_derivatives_enable =
			compute_derivatives_enable.computeDerivativeGroupQuads == VK_TRUE ||
			compute_derivatives_enable.computeDerivativeGroupLinear == VK_TRUE;
	bool const use_vk13_enable = vk13_enable.shaderZeroInitializeWorkgroupMemory == VK_TRUE;
	bool const use_zero_init_workgroup_enable =
			zero_init_workgroup_enable.shaderZeroInitializeWorkgroupMemory == VK_TRUE;
	bool const use_variable_pointers_enable =
			variable_pointers_enable.variablePointersStorageBuffer == VK_TRUE ||
			variable_pointers_enable.variablePointers == VK_TRUE;
	bool const use_workgroup_memory_explicit_layout_enable =
			workgroup_memory_explicit_layout_enable.workgroupMemoryExplicitLayout == VK_TRUE ||
			workgroup_memory_explicit_layout_enable.workgroupMemoryExplicitLayoutScalarBlockLayout == VK_TRUE ||
			workgroup_memory_explicit_layout_enable.workgroupMemoryExplicitLayout8BitAccess == VK_TRUE ||
			workgroup_memory_explicit_layout_enable.workgroupMemoryExplicitLayout16BitAccess == VK_TRUE;
	if (cfg.binding_model == BindingModel::DescriptorHeap) {
		push_feature(&descriptor_heap_enable);
		push_feature(&untyped_ptr_enable);
		use_vk12_enable = true;
	} else if (needs_untyped_pointers) {
		push_feature(&untyped_ptr_enable);
	}
	if (has_vulkan_1_4 && use_vk14_enable) { push_feature(&vk14_enable); }
	if (!has_vulkan_1_4 && use_shader_expect_assume_enable) { push_feature(&shader_expect_assume_enable); }
	if (!has_vulkan_1_4 && use_shader_float_controls2_enable) { push_feature(&shader_float_controls2_enable); }
	if (!has_vulkan_1_4 && use_subgroup_rotate_enable) { push_feature(&subgroup_rotate_enable); }
	if (use_compute_derivatives_enable) { push_feature(&compute_derivatives_enable); }
	if (maximal_reconvergence_enable.shaderMaximalReconvergence == VK_TRUE) {
		push_feature(&maximal_reconvergence_enable);
	}
	if (quad_control_enable.shaderQuadControl == VK_TRUE) { push_feature(&quad_control_enable); }
	if (subgroup_uniform_control_flow_enable.shaderSubgroupUniformControlFlow == VK_TRUE) {
		push_feature(&subgroup_uniform_control_flow_enable);
	}
	if (has_vulkan_1_3 && use_vk13_enable) { push_feature(&vk13_enable); }
	if (!has_vulkan_1_3 && use_zero_init_workgroup_enable) { push_feature(&zero_init_workgroup_enable); }
	if (use_variable_pointers_enable) { push_feature(&variable_pointers_enable); }
	if (use_workgroup_memory_explicit_layout_enable) { push_feature(&workgroup_memory_explicit_layout_enable); }
	if (shader_constant_data_enable.shaderConstantData == VK_TRUE) { push_feature(&shader_constant_data_enable); }
	if (replicated_composites_enable.shaderReplicatedComposites == VK_TRUE) {
		push_feature(&replicated_composites_enable);
	}
	if (relaxed_extended_instruction_enable.shaderRelaxedExtendedInstruction == VK_TRUE) {
		push_feature(&relaxed_extended_instruction_enable);
	}
	if (req.uses_shader_fma) { push_feature(&shader_fma_enable); }
	if (req.needs_shader_abort) { push_feature(&shader_abort_enable); }
	if (req.needs_shader_split_barrier) { push_feature(&split_barrier_enable); }
	if (req.uses_shader_atomic_float) { push_feature(&atomic_float_enable); }
	if (req.uses_shader_atomic_float2) { push_feature(&atomic_float2_enable); }
	if (req.needs_shader_float8 || req.needs_shader_float8_cooperative_matrix) {
		push_feature(&shader_float8_enable);
	}
	if (req.needs_ray_tracing_maintenance1) { push_feature(&ray_tracing_maintenance1_enable); }
	if (req.needs_ray_query_position_fetch) { push_feature(&ray_tracing_position_fetch_enable); }
	if (req.needs_shader_float16_vector_atomics) { push_feature(&atomic_float16_vector_enable); }
	if (req.needs_shader_image_int64_atomics) { push_feature(&image_atomic_int64_enable); }
	if (req.needs_shader_uniform_buffer_unsized_array) { push_feature(&uniform_buffer_unsized_array_enable); }
	if (use_vk12_enable) { push_feature(&vk12_enable); }
	if (use_storage16_enable) { push_feature(&storage16_enable); }
	if (!has_vulkan_1_2 && (req.needs_buffer_int64_atomics || req.needs_shared_int64_atomics)) {
		push_feature(&shader_atomic_int64_enable);
	}
	if (!has_vulkan_1_2 && req.needs_shader_subgroup_extended_types) {
		push_feature(&shader_subgroup_extended_types_enable);
	}
	if (req.uses_shader_clock) { push_feature(&shader_clock_enable); }
	if (req.uses_cooperative_matrix) { push_feature(&cooperative_matrix_enable); }
	if (needs_bfloat16) { push_feature(&bfloat16_enable); }
	if (req.needs_integer_dot_product) { push_feature(&integer_dot_product_enable); }
	if (req.needs_ray_query) {
		push_feature(&accel_struct_enable);
		push_feature(&ray_query_enable);
	}
	if (needs_subgroup_size_control) { push_feature(&subgroup_size_control_enable); }
	if (needs_bda) { push_feature(&bda_features); }
	enabled_compute_features.prepend(feature_chain, false);
	device_ci.pNext = feature_chain;

	VkDevice device = VK_NULL_HANDLE;
	if (vkCreateDevice(physical_device, &device_ci, nullptr, &device) != VK_SUCCESS) {
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::VkCreateDeviceFailed);
	}

	VkShaderModuleCreateInfo const module_ci = {
			.sType	  = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.pNext	  = nullptr,
			.flags	  = 0,
			.codeSize = spirv.size() * sizeof(uint32_t),
			.pCode	  = spirv.data(),
	};

	VkShaderModule shader_module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(device, &module_ci, nullptr, &shader_module) != VK_SUCCESS) {
		vkDestroyDevice(device, nullptr);
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::VkCreateShaderModuleFailed);
	}

	auto reflected = reflect_descriptor_bindings(spirv);

	std::map<uint32_t, std::vector<VkDescriptorSetLayoutBinding>> set_bindings;
	for (const auto &b: reflected) {
		auto &vec = set_bindings[b.set];
		vec.push_back(VkDescriptorSetLayoutBinding{
				.binding			= b.binding,
				.descriptorType		= b.type,
				.descriptorCount	= b.count,
				.stageFlags			= VK_SHADER_STAGE_COMPUTE_BIT,
				.pImmutableSamplers = nullptr,
		});
	}

	std::vector<VkDescriptorSetLayout> descriptor_set_layouts;
	std::vector<VkDescriptorSetLayout> pipeline_set_layouts;
	if (!set_bindings.empty()) {
		uint32_t const max_set = set_bindings.rbegin()->first;
		pipeline_set_layouts.assign(max_set + 1, VK_NULL_HANDLE);
		descriptor_set_layouts.reserve(set_bindings.size());
		for (auto &[set_idx, bindings]: set_bindings) {
			VkDescriptorSetLayoutCreateInfo const ds_layout_ci = {
					.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
					.pNext = nullptr,
					.flags = (cfg.binding_model == BindingModel::PushDescriptor
									  ? static_cast<VkDescriptorSetLayoutCreateFlags>(
												VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR)
									  : VkDescriptorSetLayoutCreateFlags{0}) |
							 (cfg.binding_model == BindingModel::DescriptorBuffer
									  ? static_cast<VkDescriptorSetLayoutCreateFlags>(
												VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT)
									  : VkDescriptorSetLayoutCreateFlags{0}),
					.bindingCount = uint32_t(bindings.size()),
					.pBindings	  = bindings.data(),
			};

			VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
			if (vkCreateDescriptorSetLayout(device, &ds_layout_ci, nullptr, &set_layout) != VK_SUCCESS) {
				for (VkDescriptorSetLayout created: descriptor_set_layouts) {
					vkDestroyDescriptorSetLayout(device, created, nullptr);
				}
				vkDestroyShaderModule(device, shader_module, nullptr);
				vkDestroyDevice(device, nullptr);
				vkDestroyInstance(instance, nullptr);
				return runtime_fail(RuntimeFailure::VkCreateDescriptorSetLayoutFailed, std::to_string(set_idx));
			}
			descriptor_set_layouts.push_back(set_layout);
			pipeline_set_layouts[set_idx] = set_layout;
		}
	}

	VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
	if (cfg.binding_model != BindingModel::DescriptorHeap) {
		uint32_t const push_constant_size = physical_device_props.limits.maxPushConstantsSize;
		if (push_constant_size == 0) {
			vkDestroyShaderModule(device, shader_module, nullptr);
			vkDestroyDevice(device, nullptr);
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(RuntimeFailure::VkCreatePipelineLayoutFailed, "device reports maxPushConstantsSize=0");
		}
		VkPushConstantRange const push_range = {
				.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
				.offset		= 0,
				.size		= push_constant_size,
		};

		VkPipelineLayoutCreateInfo const layout_ci = {
				.sType					= VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				.pNext					= nullptr,
				.flags					= 0,
				.setLayoutCount			= uint32_t(pipeline_set_layouts.size()),
				.pSetLayouts			= pipeline_set_layouts.empty() ? nullptr : pipeline_set_layouts.data(),
				.pushConstantRangeCount = 1,
				.pPushConstantRanges	= &push_range,
		};

		if (vkCreatePipelineLayout(device, &layout_ci, nullptr, &pipeline_layout) != VK_SUCCESS) {
			for (VkDescriptorSetLayout set_layout: descriptor_set_layouts) {
				vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
			}
			vkDestroyShaderModule(device, shader_module, nullptr);
			vkDestroyDevice(device, nullptr);
			vkDestroyInstance(instance, nullptr);
			return runtime_fail(
					RuntimeFailure::VkCreatePipelineLayoutFailed,
					fmt::format("vkCreatePipelineLayout failed (maxPushConstantsSize={})", push_constant_size));
		}
	}

	VkPipeline pipeline = VK_NULL_HANDLE;

	VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_subgroup_size_create_info = {
			.sType				  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
			.pNext				  = nullptr,
			.requiredSubgroupSize = cfg.required_subgroup_size,
	};

	VkPipelineShaderStageCreateInfo const stage_create_info = {
			.sType				 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.pNext				 = (cfg.required_subgroup_size > 0 ? &required_subgroup_size_create_info : nullptr),
			.flags				 = (cfg.require_full_subgroups ? static_cast<VkPipelineShaderStageCreateFlags>(
															 VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)
															   : VkPipelineShaderStageCreateFlags{0}),
			.stage				 = VK_SHADER_STAGE_COMPUTE_BIT,
			.module				 = shader_module,
			.pName				 = "main",
			.pSpecializationInfo = nullptr,
	};

	VkPipelineCreateFlags2CreateInfoKHR pipeline_flags2_ci = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
			.pNext = nullptr,
			.flags = VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR |
					 VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
	};
	VkComputePipelineCreateInfo const pipeline_ci = {
			.sType	= VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			.pNext	= (cfg.binding_model == BindingModel::DescriptorHeap ? &pipeline_flags2_ci : nullptr),
			.flags	= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR |
					  (cfg.binding_model == BindingModel::DescriptorBuffer
							   ? VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
							   : 0U),
			.stage	= stage_create_info,
			.layout = (cfg.binding_model == BindingModel::DescriptorHeap ? VK_NULL_HANDLE : pipeline_layout),
			.basePipelineHandle = VK_NULL_HANDLE,
			.basePipelineIndex	= 0,
	};

	if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline) != VK_SUCCESS) {
		if (pipeline_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, pipeline_layout, nullptr); }
		for (VkDescriptorSetLayout set_layout: descriptor_set_layouts) {
			vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
		}
		vkDestroyShaderModule(device, shader_module, nullptr);
		vkDestroyDevice(device, nullptr);
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::VkCreateComputePipelineFailed);
	}

	auto vkGetPipelineExecutablePropertiesKHR = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
			vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
	auto vkGetPipelineExecutableInternalRepresentationsKHR =
			reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
					vkGetDeviceProcAddr(device, "vkGetPipelineExecutableInternalRepresentationsKHR"));

	if ((vkGetPipelineExecutablePropertiesKHR == nullptr) ||
		(vkGetPipelineExecutableInternalRepresentationsKHR == nullptr)) {
		return runtime_fail(RuntimeFailure::MissingPipelineExecutableFunctions);
	}
	VkPipelineInfoKHR const	 pipeline_info = {
			 .sType	   = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
			 .pNext	   = nullptr,
			 .pipeline = pipeline,
	 };

	uint32_t exe_count = 0;
	vkGetPipelineExecutablePropertiesKHR(device, &pipeline_info, &exe_count, nullptr);

	if (exe_count != 1) { return runtime_fail(RuntimeFailure::UnexpectedExecutableCount); }

	VkPipelineExecutablePropertiesKHR executable = {
			.sType		  = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
			.pNext		  = nullptr,
			.stages		  = 0,
			.name		  = "",
			.description  = "",
			.subgroupSize = 0,
	};
	vkGetPipelineExecutablePropertiesKHR(device, &pipeline_info, &exe_count, &executable);

	VkPipelineExecutableInfoKHR const exe_info = {
			.sType			 = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
			.pNext			 = nullptr,
			.pipeline		 = pipeline,
			.executableIndex = 0,
	};

	uint32_t repr_count = 0;

	vkGetPipelineExecutableInternalRepresentationsKHR(device, &exe_info, &repr_count, nullptr);

	std::vector<std::optional<std::string>>			   text_reprs(repr_count);
	std::vector<VkPipelineExecutableInternalRepresentationKHR> representations(repr_count);
	std::vector<std::vector<char>>							   buffers(repr_count);
	for (uint32_t repr_index = 0; repr_index < repr_count; ++repr_index) {
		representations[repr_index] = {
				.sType		 = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR,
				.pNext		 = nullptr,
				.name		 = "",
				.description = "",
				.isText		 = VK_FALSE,
				.dataSize	 = 0,
				.pData		 = nullptr,
		};
	}

	(void) vkGetPipelineExecutableInternalRepresentationsKHR(device, &exe_info, &repr_count, representations.data());
	for (uint32_t repr_index = 0; repr_index < repr_count; ++repr_index) {
		buffers[repr_index].resize(representations[repr_index].dataSize);

		representations[repr_index].pData	 = buffers[repr_index].data();
		representations[repr_index].dataSize = buffers[repr_index].size();
	}
	VkResult const repr_result =
			vkGetPipelineExecutableInternalRepresentationsKHR(device, &exe_info, &repr_count, representations.data());
	if (repr_result != VK_SUCCESS && repr_result != VK_INCOMPLETE) {
		return runtime_fail(RuntimeFailure::FailedToSelectAsmRepresentation);
	}

	for (uint32_t repr_index = 0; repr_index < repr_count; ++repr_index) {
		if (representations[repr_index].isText == 0U) { continue; }

		size_t repr_size = buffers[repr_index].size();
		if (repr_size > 0 && buffers[repr_index][repr_size - 1] == '\0') { --repr_size; }

		text_reprs[repr_index].emplace(buffers[repr_index].data(), repr_size);
	}


	if ((options.target == RuntimeOutputTarget::FinalNir || options.target == RuntimeOutputTarget::Asm) &&
		text_reprs.empty()) {
		vkDestroyPipeline(device, pipeline, nullptr);
		if (pipeline_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, pipeline_layout, nullptr); }
		for (VkDescriptorSetLayout set_layout: descriptor_set_layouts) {
			vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
		}
		vkDestroyShaderModule(device, shader_module, nullptr);
		vkDestroyDevice(device, nullptr);
		vkDestroyInstance(instance, nullptr);
		return runtime_fail(RuntimeFailure::NoTextInternalRepresentation,
							cfg.gpu_key + ":" + std::to_string(exe_count));
	}
	using namespace std::string_view_literals;
	constexpr std::array nir_names{
			"Final NIR"sv,
			"NIR shader"sv,
			"NIR Shader(s)"sv,
			"NIR (MESA_SHADER_COMPUTE)"sv,
	};
	constexpr std::array asm_names{
			"Assembly"sv,
			"GEN Assembly"sv,
			"NAK assembly"sv,
			"IR3 Assembly"sv,
			"QPU (MESA_SHADER_COMPUTE)"sv,
	};

	std::span<const std::string_view> const names_references =
			(options.target == RuntimeOutputTarget::FinalNir
					 ? std::span<const std::string_view>(nir_names)
					 : /* RuntimeOutputTarget::Asm */ std::span<const std::string_view>(asm_names));

	for (uint32_t repr_index = 0; repr_index < repr_count; ++repr_index) {
		if (std::ranges::find(names_references, std::string_view(representations[repr_index].name)) !=
			names_references.end()) {
			if (!text_reprs[repr_index].has_value()) { continue; }
			out_text = *text_reprs[repr_index];
			goto done;
		}
	}

	vkDestroyPipeline(device, pipeline, nullptr);
	if (pipeline_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, pipeline_layout, nullptr); }
	for (VkDescriptorSetLayout set_layout: descriptor_set_layouts) {
		vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
	}
	vkDestroyShaderModule(device, shader_module, nullptr);
	vkDestroyDevice(device, nullptr);
	vkDestroyInstance(instance, nullptr);
	return runtime_fail(options.target == RuntimeOutputTarget::FinalNir
								? RuntimeFailure::FailedToSelectFinalNirRepresentation
								: RuntimeFailure::FailedToSelectAsmRepresentation);

done:
	vkDestroyPipeline(device, pipeline, nullptr);
	if (pipeline_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, pipeline_layout, nullptr); }
	for (VkDescriptorSetLayout set_layout: descriptor_set_layouts) {
		vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
	}
	vkDestroyShaderModule(device, shader_module, nullptr);
	vkDestroyDevice(device, nullptr);
	vkDestroyInstance(instance, nullptr);

	return runtime_ok();
}
