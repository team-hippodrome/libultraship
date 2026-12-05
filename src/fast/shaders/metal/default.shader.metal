@prism(type='metal', name='Fast3D Metal Shader', version='1.0.0', description='Ported shader to prism', author='Emill & Prism Team')

#include <metal_stdlib>
using namespace metal;

// BEGIN VERTEX SHADER
struct FrameUniforms {
    int frameCount;
    float noiseScale;
};

struct DrawUniforms {
    int textureFiltering[6];
    @if(o_prim_depth)
    float prim_depth;
    @end
};

struct FragOut {
    @if(o_rgba16_blend_store)
    float4 color [[color(0), raster_order_group(0)]];
    @else
    float4 color [[color(0)]];
    @end
    @if(o_alpha && !o_rgba16_blend_store)
    // PORT: dual-source blending: colour blends by color1.a; the alpha written is color.a, the N64's coverage bit
    float4 color1 [[color(0), index(1)]];
    @end
    @if(o_prim_depth)
    float depth [[depth(any)]];
    @end
};

struct Vertex {
    float4 position [[attribute(@{get_vertex_index()})]];
    @{update_floats(4)}
    @for(i in 0..2)
        @if(o_textures[i])
            float2 texCoord@{i} [[attribute(@{get_vertex_index()})]];
            @{update_floats(2)}
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        float texClampS@{i} [[attribute(@{get_vertex_index()})]];
                    @else
                        float texClampT@{i} [[attribute(@{get_vertex_index()})]];
                    @end
                    @{update_floats(1)}
                @end
            @end
        @end
    @end
    @if(o_fog)
        float4 fog [[attribute(@{get_vertex_index()})]];
        @{update_floats(4)}
    @end
    @if(o_grayscale)
        float4 grayscale [[attribute(@{get_vertex_index()})]];
        @{update_floats(4)}
    @end
    @for(i in 0..o_inputs)
        @if(o_alpha)
            float4 input@{i + 1} [[attribute(@{get_vertex_index()})]];
            @{update_floats(4)}
        @else
            float3 input@{i + 1} [[attribute(@{get_vertex_index()})]];
            @{update_floats(3)}
        @end
    @end
};

struct ProjectedVertex {
    @for(i in 0..2)
        @if(o_textures[i])
            float2 texCoord@{i};
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        float texClampS@{i};
                    @else
                        float texClampT@{i};
                    @end
                @end
            @end
        @end
    @end
    @if(o_fog)
        float4 fog;
    @end
    @if(o_grayscale)
        float4 grayscale;
    @end
    @for(i in 0..o_inputs)
        @if(o_alpha)
            float4 input@{i + 1};
        @else
            float3 input@{i + 1};
        @end
    @end
    // The RDP shades linearly in screen space; inputs go out multiplied by w and are divided by the
    // interpolated w in the fragment shader, which cancels the perspective weighting (see the OpenGL shader)
    float shadeW;
    float4 position [[position]];
};

vertex ProjectedVertex vertexShader(Vertex in [[stage_in]]) {
    ProjectedVertex out;
    @for(i in 0..2)
        @if(o_textures[i])
            out.texCoord@{i} = in.texCoord@{i};
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        out.texClampS@{i} = in.texClampS@{i};
                    @else
                        out.texClampT@{i} = in.texClampT@{i};
                    @end
                @end
            @end
        @end
    @end
    @if(o_fog)
        out.fog = in.fog * in.position.w;
    @end
    @if(o_grayscale)
        out.grayscale = in.grayscale;
    @end
    @for(i in 0..o_inputs)
         out.input@{i + 1} = in.input@{i + 1} * in.position.w;
    @end
    out.shadeW = in.position.w;
    out.position = in.position;
    return out;
}
// END - BEGIN FRAGMENT SHADER

float mod(float x, float y) {
    return float(x - y * floor(x / y));
}

float3 mod(float3 a, float3 b) {
    return float3(a.x - b.x * floor(a.x / b.x), a.y - b.y * floor(a.y / b.y), a.z - b.z * floor(a.z / b.z));
}

float4 mod(float4 a, float4 b) {
    return float4(a.x - b.x * floor(a.x / b.x), a.y - b.y * floor(a.y / b.y), a.z - b.z * floor(a.z / b.z), a.w - b.w * floor(a.w / b.w));
}

#define WRAP(x, low, high) mod((x)-(low), (high)-(low)) + (low)
#define TEX_OFFSET(tex, texSmplr, texCoord, off, texSize) tex.sample(texSmplr, texCoord - off / texSize)

float4 filter3point(thread const texture2d<float> tex, thread const sampler texSmplr, thread const float2& texCoord, thread const float2& texSize) {
    float2 offset = fract((texCoord * texSize) - float2(0.5));
    offset -= float2(step(1.0, offset.x + offset.y));
    float4 c0 = TEX_OFFSET(tex, texSmplr, texCoord, offset, texSize);
    float4 c1 = TEX_OFFSET(tex, texSmplr, texCoord, float2(offset.x - sign(offset.x), offset.y), texSize);
    float4 c2 = TEX_OFFSET(tex, texSmplr, texCoord, float2(offset.x, offset.y - sign(offset.y)), texSize);
    return c0 + abs(offset.x) * (c1 - c0) + abs(offset.y) * (c2 - c0);
}

float4 hookTexture2D(thread const texture2d<float> tex, thread const sampler texSmplr, thread const float2& uv, thread const float2& texSize, thread const int filtering) {
@if(o_three_point_filtering)
    if(filtering == @{FILTER_THREE_POINT}) {
        return filter3point(tex, texSmplr, uv, texSize);
    }
@end
    return tex.sample(texSmplr, uv);
}

float random(float3 value) {
    float random = dot(sin(value), float3(12.9898, 78.233, 37.719));
    return fract(sin(random) * 143758.5453);
}

// The RDP color combiner reads an eight-value signed 9-bit noise input.
// Alpha compare keeps the ordinary uniform random value instead.
float n64_noise(float r) {
    float v = floor(r * 8.0) * 64.0 + 32.0;
    return (v >= 384.0 ? v - 512.0 : v) / 255.0;
}

fragment FragOut fragmentShader(
    ProjectedVertex inW [[stage_in]],
    constant FrameUniforms &frameUniforms [[buffer(0)]],
    @if(o_rgba16_blend_store)
    float4 framebuffer_color [[color(0), raster_order_group(0)]],
    @end
    constant DrawUniforms &drawUniforms [[buffer(1)]]
@if(o_textures[0])
    , texture2d<float> uTex0 [[texture(0)]], sampler uTex0Smplr [[sampler(0)]]
@end
@if(o_textures[1])
    , texture2d<float> uTex1 [[texture(1)]], sampler uTex1Smplr [[sampler(1)]]
@end
@if(o_masks[0])
    , texture2d<float> uTexMask0 [[texture(2)]]
@end
@if(o_masks[1])
    , texture2d<float> uTexMask1 [[texture(3)]]
@end
@if(o_blend[0])
    , texture2d<float> uTexBlend0 [[texture(4)]]
@end
@if(o_blend[1])
    , texture2d<float> uTexBlend1 [[texture(5)]]
@end
) {
    ProjectedVertex in = inW;
    @if(o_fog)
        in.fog /= inW.shadeW;
    @end
    @for(i in 0..o_inputs)
        in.input@{i + 1} /= inW.shadeW;
    @end
    @for(i in 0..2)
        @if(o_textures[i])
            @{s = o_clamp[i][0]}
            @{t = o_clamp[i][1]}
            float2 texSize@{i} = float2(uTex@{i}.get_width(), uTex@{i}.get_height());
            // RDP S10.5 is quantized before a tile left shift amplifies it.
            @for(j in 0..2)
                @if(!(o_tex_coord_precision[i][j] == 0))
                    @{mode = o_tex_coord_precision[i][j]}
                    @{code = mode - (8 * (mode / 8))}
                    float uvStep@{(i * 2) + j} = exp2(1.0 - float(@{code}));
                    float uvPhase@{(i * 2) + j} = float(@{mode / 8}) * 0.25;
                    @if(j == 0)
                        in.texCoord@{i}.x = (floor((in.texCoord@{i}.x * texSize@{i}.x - uvPhase@{(i * 2) + j}) / uvStep@{(i * 2) + j}) * uvStep@{(i * 2) + j} + uvPhase@{(i * 2) + j}) / texSize@{i}.x;
                    @else
                        in.texCoord@{i}.y = (floor((in.texCoord@{i}.y * texSize@{i}.y - uvPhase@{(i * 2) + j}) / uvStep@{(i * 2) + j}) * uvStep@{(i * 2) + j} + uvPhase@{(i * 2) + j}) / texSize@{i}.y;
                    @end
                @end
            @end
            @if(!s && !t)
                float2 vTexCoordAdj@{i} = in.texCoord@{i};
            @else
                @if(s && t)
                    float2 vTexCoordAdj@{i} = fast::clamp(in.texCoord@{i}, float2(0.5) / texSize@{i}, float2(in.texClampS@{i}, in.texClampT@{i}));
                @elseif(s)
                    float2 vTexCoordAdj@{i} = float2(fast::clamp(in.texCoord@{i}.x, 0.5 / texSize@{i}.x, in.texClampS@{i}), in.texCoord@{i}.y);
                @else
                    float2 vTexCoordAdj@{i} = float2(in.texCoord@{i}.x, fast::clamp(in.texCoord@{i}.y, 0.5 / texSize@{i}.y, in.texClampT@{i}));
                @end
            @end

            float4 texVal@{i} = hookTexture2D(uTex@{i}, uTex@{i}Smplr, vTexCoordAdj@{i}, texSize@{i}, drawUniforms.textureFiltering[@{i}]);

            @if(o_masks[i])
                float2 maskSize@{i} = float2(uTexMask@{i}.get_width(), uTexMask@{i}.get_height());
                float4 maskVal@{i} = hookTexture2D(uTexMask@{i}, uTex@{i}Smplr, vTexCoordAdj@{i}, maskSize@{i}, drawUniforms.textureFiltering[@{i}]);
                @if(o_blend[i])
                    float4 blendVal@{i} = hookTexture2D(uTexBlend@{i}, uTex@{i}Smplr, vTexCoordAdj@{i}, texSize@{i}, drawUniforms.textureFiltering[@{i}]);
                @else
                    float4 blendVal@{i} = float4(0, 0, 0, 0);
                @end

                texVal@{i} = mix(texVal@{i}, blendVal@{i}, maskVal@{i}.w);
            @end
        @end
    @end
    
    @if(o_alpha)
        float4 texel;
    @else
        float3 texel;
    @end

    @if(o_2cyc)
        @{f_range = 2}
    @else
        @{f_range = 1}
    @end

    @for(c in 0..f_range)
        @if(c == 1)
            @if(o_alpha)
                @if(o_c[c][1][2] == SHADER_COMBINED)
                    texel.w = WRAP(texel.w, -1.01, 1.01);
                @else
                    texel.w = WRAP(texel.w, -0.51, 1.51);
                @end
            @end

            @if(o_c[c][0][2] == SHADER_COMBINED)
                texel.xyz = WRAP(texel.xyz, -1.01, 1.01);
            @else
                texel.xyz = WRAP(texel.xyz, -0.51, 1.51);
            @end
        @end

        @if(!o_color_alpha_same[c] && o_alpha)
            texel = float4(@{
            append_formula(o_c[c], o_do_single[c][0],
                           o_do_multiply[c][0], o_do_mix[c][0], false, false, true, c == 0)
            }, @{append_formula(o_c[c], o_do_single[c][1],
                           o_do_multiply[c][1], o_do_mix[c][1], true, true, true, c == 0)
            });
        @else
            texel = @{append_formula(o_c[c], o_do_single[c][0],
                           o_do_multiply[c][0], o_do_mix[c][0], o_alpha, false,
                           o_alpha, c == 0)};
        @end
    @end

    @if(o_texture_edge && o_alpha)
        if (texel.w > 0.19) texel.w = 1.0; else discard_fragment();
    @end

    texel = WRAP(texel, -0.51, 1.51);
    texel = clamp(texel, 0.0, 1.0);
    // TODO discard if alpha is 0?

    @if(o_fog)
        @if(o_alpha)
            texel = float4(mix(texel.xyz, in.fog.xyz, in.fog.w), texel.w);
        @else
            texel = mix(texel, in.fog.xyz, in.fog.w);
        @end
    @end

    @if(o_grayscale)
        float intensity = (texel.x + texel.y + texel.z) / 3.0;
        float3 new_texel = in.grayscale.xyz * intensity;
        texel.xyz = mix(texel.xyz, new_texel, in.grayscale.w);
    @end

    @if(o_alpha && o_noise)
        float2 coords = in.position.xy * frameUniforms.noiseScale;
        texel.w *= round(saturate(random(float3(floor(coords), float(frameUniforms.frameCount))) + texel.w - 0.5));
    @end

    FragOut out;
    @if(o_alpha)
        @if(o_alpha_threshold)
            if (texel.w < 8.0 / 256.0) discard_fragment();
        @end
        @if(o_invisible)
            texel.w = 0.0;
        @end
        // Compose both forced standard RDP blends with their 5-bit factors.
        @if(o_blend_alpha_twice)
            float blend_alpha8 = floor(texel.w * 255.0 + 0.5);
            float blend_weight = floor(blend_alpha8 / 8.0) / 32.0;
            // The final RDP blender bypasses an opaque standard blend; the first never does.
            texel.w = blend_weight * (blend_alpha8 >= 255.0 ? 1.0 : blend_weight);
        @end
        // A final forced standard blend uses 5-bit factors; opaque alpha bypasses it.
        @if(o_standard_blend_alpha_5bit)
            float final_alpha8 = floor(texel.w * 255.0 + 0.5);
            float final_alpha_dither = 0.0;
            @if(o_standard_alpha_dither_pattern)
                int2 blend_pixel = int2(floor(in.position.xy * frameUniforms.noiseScale));
                @if(o_standard_alpha_dither_bayer)
                    const int blend_dither_matrix[16] = {0, 4, 1, 5, 4, 0, 5, 1, 3, 7, 2, 6, 7, 3, 6, 2};
                @else
                    const int blend_dither_matrix[16] = {0, 6, 1, 7, 4, 2, 5, 3, 3, 5, 2, 4, 7, 1, 6, 0};
                @end
                final_alpha_dither = float(blend_dither_matrix[(blend_pixel.y & 3) * 4 + (blend_pixel.x & 3)]);
                @if(o_standard_alpha_dither_invert)
                    final_alpha_dither = 7.0 - final_alpha_dither;
                @end
            @end
            @if(o_standard_alpha_dither_noise)
                final_alpha_dither = floor(random(float3(floor(in.position.xy * frameUniforms.noiseScale), float(frameUniforms.frameCount))) * 8.0);
            @end
            final_alpha8 = min(final_alpha8 + final_alpha_dither, 255.0);
            texel.w = final_alpha8 >= 255.0 ? 1.0 : floor(final_alpha8 / 8.0) / 32.0;
        @end
        @if(o_rgba16_blend_store)
            // Read/write the same attachment in primitive order. The RDP stores
            // five color bits after each blend, before the next primitive reads it.
            float3 rgba16_dither = float3(0.0);
            @if(o_rgba16_dither_pattern)
                int2 store_pixel = int2(floor(in.position.xy * frameUniforms.noiseScale));
                @if(o_rgba16_dither_bayer)
                    const int store_matrix[16] = {0, 4, 1, 5, 4, 0, 5, 1, 3, 7, 2, 6, 7, 3, 6, 2};
                @else
                    const int store_matrix[16] = {0, 6, 1, 7, 4, 2, 5, 3, 3, 5, 2, 4, 7, 1, 6, 0};
                @end
                rgba16_dither = float3(float(store_matrix[(store_pixel.y & 3) * 4 + (store_pixel.x & 3)]));
            @end
            @if(o_rgba16_dither_noise)
                uint store_noise = uint(floor(random(float3(floor(in.position.xy * frameUniforms.noiseScale), float(frameUniforms.frameCount))) * 512.0));
                rgba16_dither = float3(store_noise & 7, (store_noise >> 3) & 7, (store_noise >> 6) & 7);
            @end
            float3 memory8 = floor(saturate(framebuffer_color.xyz) * 255.0 + 0.5);
            float3 memory5 = floor(memory8 / 8.0) * 8.0;
            @if(o_rgba16_dither_enabled)
                memory5 = min(float3(248.0), memory5 + step(rgba16_dither + 1.0, memory8 - memory5) * 8.0);
            @end
            float3 source8 = floor(saturate(texel.xyz) * 255.0 + 0.5);
            float3 blended8 = floor(source8 * texel.w + memory5 * (1.0 - texel.w));
            float3 stored5 = floor(blended8 / 8.0) * 8.0;
            @if(o_rgba16_dither_enabled)
                stored5 = min(float3(248.0), stored5 + step(rgba16_dither + 1.0, blended8 - stored5) * 8.0);
            @end
            out.color = float4(stored5 / 255.0, 1.0);
        @else
        // PORT: an N64 colour image's alpha bit is pixel coverage: every pixel a primitive draws (not discarded by
        // the alpha compare) reads as present afterwards, whatever its blend alpha (striped signs with transparent
        // texels, translucent flames drawn into render-to-texture images). Draws that only keep the memory colour
        // (o_invisible) leave it as it was.
        @if(o_invisible)
            out.color = float4(texel.xyz, 0.0);
        @else
            out.color = float4(texel.xyz, 1.0);
        @end
        out.color1 = float4(0.0, 0.0, 0.0, texel.w);
        @end
    @else
        out.color = float4(texel, 1.0);
    @end
    @if(o_prim_depth)
        out.depth = drawUniforms.prim_depth;
    @end
    return out;
}
