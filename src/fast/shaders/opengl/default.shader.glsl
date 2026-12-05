@prism(type='fragment', name='Fast3D Fragment Shader', version='1.0.0', description='Ported shader to prism', author='Emill & Prism Team')

@{GLSL_VERSION}

@if(VERTEX_SHADER)
    @{attr} vec4 aVtxPos;

    @for(i in 0..2)
        @if(o_textures[i])
            @{attr} vec2 aTexCoord@{i};
            @{out} vec2 vTexCoord@{i};
            @{update_floats(2)}
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        @{attr} float aTexClampS@{i};
                        @{out} float vTexClampS@{i};
                    @else
                        @{attr} float aTexClampT@{i};
                        @{out} float vTexClampT@{i};
                    @end
                    @{update_floats(1)}
                @end
            @end
        @end
    @end

    @if(o_fog)
        @{attr} vec4 aFog;
        @{out} vec4 vFogW;
        @{update_floats(4)}
    @end

    @if(o_grayscale)
        @{attr} vec4 aGrayscaleColor;
        @{out} vec4 vGrayscaleColor;
        @{update_floats(4)}
    @end

    @for(i in 0..o_inputs)
        @if(o_alpha)
            @{attr} vec4 aInput@{i + 1};
            @{out} vec4 vInputW@{i + 1};
            @{update_floats(4)}
        @else
            @{attr} vec3 aInput@{i + 1};
            @{out} vec3 vInputW@{i + 1};
            @{update_floats(3)}
        @end
    @end
    // The RDP interpolates shade (and the fog in it) linearly in screen space; only texture coordinates get
    // perspective correction. Inputs go out multiplied by w and are divided by the interpolated w in the fragment
    // shader, which cancels the perspective weighting (and stays right where the GPU clips at the near plane).
    @{out} float vShadeW;

    void main() {
        @for(i in 0..2)
            @if(o_textures[i])
                vTexCoord@{i} = aTexCoord@{i};
                @for(j in 0..2)
                    @if(o_clamp[i][j])
                        @if(j == 0)
                            vTexClampS@{i} = aTexClampS@{i};
                        @else
                            vTexClampT@{i} = aTexClampT@{i};
                        @end
                    @end
                @end
            @end
        @end
        @if(o_fog)
            vFogW = aFog * aVtxPos.w;
        @end
        @if(o_grayscale)
            vGrayscaleColor = aGrayscaleColor;
        @end
        @for(i in 0..o_inputs)
            vInputW@{i + 1} = aInput@{i + 1} * aVtxPos.w;
        @end
        vShadeW = aVtxPos.w;
        gl_Position = aVtxPos;
        @if(opengles)
            gl_Position.z *= 0.3f;
        @end
    }
@else
    @if(dual_out)
    // PORT: dual-source blending (gfx_opengl.cpp binds them to colour 0, index 0 and 1): colour blends by
    // vOutColor1.a; the alpha written is vOutColor.a
    out vec4 vOutColor;
    out vec4 vOutColor1;
    @end
    @if(dual_out_es)
    layout(location = 0, index = 0) out vec4 vOutColor;
    layout(location = 0, index = 1) out vec4 vOutColor1;
    @end
    @if(single_out)
    out vec4 vOutColor;
    @end
    @if(o_rgba16_blend_store)
    // GL_EXT_shader_framebuffer_fetch: the output starts as the target's colour
    inout vec4 vOutColor;
    @end

    @for(i in 0..2)
        @if(o_textures[i])
            @{attr} vec2 vTexCoord@{i};
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        @{attr} float vTexClampS@{i};
                    @else
                        @{attr} float vTexClampT@{i};
                    @end
                @end
            @end
        @end
    @end

    @if(o_fog) @{attr} vec4 vFogW;
    @if(o_grayscale) @{attr} vec4 vGrayscaleColor;

    @for(i in 0..o_inputs)
        @if(o_alpha)
            @{attr} vec4 vInputW@{i + 1};
        @else
            @{attr} vec3 vInputW@{i + 1};
        @end
    @end
    @{attr} float vShadeW;

    @if(o_textures[0]) uniform sampler2D uTex0;
    @if(o_textures[1]) uniform sampler2D uTex1;

    @if(o_masks[0]) uniform sampler2D uTexMask0;
    @if(o_masks[1]) uniform sampler2D uTexMask1;

    @if(o_blend[0]) uniform sampler2D uTexBlend0;
    @if(o_blend[1]) uniform sampler2D uTexBlend1;

    uniform int frame_count;
    uniform float noise_scale;
    uniform float framebuffer_height;

    @if(o_prim_depth)
    uniform float prim_depth;
    @end

    uniform int texture_width[2];
    uniform int texture_height[2];
    uniform int texture_filtering[2];

    #define TEX_OFFSET(off) @{texture}(tex, texCoord - off / texSize)
    #define WRAP(x, low, high) clamp((x), (low), (high))

    float random(in vec3 value) {
        float random = dot(sin(value), vec3(12.9898, 78.233, 37.719));
        return fract(sin(random) * 143758.5453);
    }

    // PORT: the colour combiner's NOISE input as the RDP makes it: ((rand & 7) << 6) | 0x20, read as a 9-bit
    // input (32, 96, 160, 224, 288, 352, then -96 and -32, of 255). Its mean is about 0.5, but the two values
    // over 255 wrap to negative ones when the next cycle multiplies by them (powder and mist effects:
    // (PRIM - ENV) * COMBINED + ENV stays close to ENV), so a uniform [0, 1) noise came out far too light.
    float n64_noise(in float r) {
        float v = floor(r * 8.0) * 64.0 + 32.0;
        return (v >= 384.0 ? v - 512.0 : v) / 255.0;
    }

    // PORT: the second cycle's multiplier is a 9-bit signed input on the RDP: a first-cycle result over 1 wraps to a
    // negative one there (n64_noise). WRAP stays a clamp everywhere else (upstream #1096).
    #define WRAP_MUL(x) (mod((x) + 1.01, 2.02) - 1.01)

    vec4 fromLinear(vec4 linearRGB){
        bvec3 cutoff = lessThan(linearRGB.rgb, vec3(0.0031308));
        vec3 higher = vec3(1.055)*pow(linearRGB.rgb, vec3(1.0/2.4)) - vec3(0.055);
        vec3 lower = linearRGB.rgb * vec3(12.92);
        return vec4(mix(higher, lower, cutoff), linearRGB.a);
    }

    vec4 filter3point(in sampler2D tex, in vec2 texCoord, in vec2 texSize) {
        vec2 offset = fract(texCoord*texSize - vec2(0.5));
        offset -= step(1.0, offset.x + offset.y);
        vec4 c0 = TEX_OFFSET(offset);
        vec4 c1 = TEX_OFFSET(vec2(offset.x - sign(offset.x), offset.y));
        vec4 c2 = TEX_OFFSET(vec2(offset.x, offset.y - sign(offset.y)));
        return c0 + abs(offset.x)*(c1-c0) + abs(offset.y)*(c2-c0);
    }

    vec4 hookTexture2D(in int id, sampler2D tex, in vec2 uv, in vec2 texSize) {
    @if(o_three_point_filtering)
        if(texture_filtering[id] == @{FILTER_THREE_POINT}) {
            return filter3point(tex, uv, texSize);
        }
    @end
        return @{texture}(tex, uv);
    }

    #define TEX_SIZE(tex) vec2(texture_width[tex], texture_height[tex])

    void main() {
        float shadeInvW = 1.0 / vShadeW;
        @if(o_fog) vec4 vFog = vFogW * shadeInvW;
        @for(i in 0..o_inputs)
            @if(o_alpha)
                vec4 vInput@{i + 1} = vInputW@{i + 1} * shadeInvW;
            @else
                vec3 vInput@{i + 1} = vInputW@{i + 1} * shadeInvW;
            @end
        @end
        @for(i in 0..2)
            @if(o_textures[i])
                @{s = o_clamp[i][0]}
                @{t = o_clamp[i][1]}

                vec2 texSize@{i} = TEX_SIZE(@{i});
                vec2 preciseTexCoord@{i} = vTexCoord@{i};
                // RDP S10.5 is quantized before a tile left shift amplifies it.
                @for(j in 0..2)
                    @if(!(o_tex_coord_precision[i][j] == 0))
                        @{mode = o_tex_coord_precision[i][j]}
                        @{code = mode - (8 * (mode / 8))}
                        float uvStep@{(i * 2) + j} = exp2(1.0 - float(@{code}));
                        float uvPhase@{(i * 2) + j} = float(@{mode / 8}) * 0.25;
                        @if(j == 0)
                            preciseTexCoord@{i}.x = (floor((preciseTexCoord@{i}.x * texSize@{i}.x - uvPhase@{(i * 2) + j}) / uvStep@{(i * 2) + j}) * uvStep@{(i * 2) + j} + uvPhase@{(i * 2) + j}) / texSize@{i}.x;
                        @else
                            preciseTexCoord@{i}.y = (floor((preciseTexCoord@{i}.y * texSize@{i}.y - uvPhase@{(i * 2) + j}) / uvStep@{(i * 2) + j}) * uvStep@{(i * 2) + j} + uvPhase@{(i * 2) + j}) / texSize@{i}.y;
                        @end
                    @end
                @end

                @if(!s && !t)
                    vec2 vTexCoordAdj@{i} = preciseTexCoord@{i};
                @else
                    @if(s && t)
                        vec2 vTexCoordAdj@{i} = clamp(preciseTexCoord@{i}, 0.5 / texSize@{i}, vec2(vTexClampS@{i}, vTexClampT@{i}));
                    @elseif(s)
                        vec2 vTexCoordAdj@{i} = vec2(clamp(preciseTexCoord@{i}.s, 0.5 / texSize@{i}.s, vTexClampS@{i}), preciseTexCoord@{i}.t);
                    @else
                        vec2 vTexCoordAdj@{i} = vec2(preciseTexCoord@{i}.s, clamp(preciseTexCoord@{i}.t, 0.5 / texSize@{i}.t, vTexClampT@{i}));
                    @end
                @end

                vec4 texVal@{i} = hookTexture2D(@{i}, uTex@{i}, vTexCoordAdj@{i}, texSize@{i});

                @if(o_masks[i])
                    @if(opengles) 
                        vec2 maskSize@{i} = vec2(textureSize(uTexMask@{i}, 0));
                    @else 
                        vec2 maskSize@{i} = textureSize(uTexMask@{i}, 0);
                    @end

                    vec4 maskVal@{i} = hookTexture2D(@{i}, uTexMask@{i}, vTexCoordAdj@{i}, maskSize@{i});

                    @if(o_blend[i])
                        vec4 blendVal@{i} = hookTexture2D(@{i}, uTexBlend@{i}, vTexCoordAdj@{i}, texSize@{i});
                    @else
                        vec4 blendVal@{i} = vec4(0, 0, 0, 0);
                    @end

                    texVal@{i} = mix(texVal@{i}, blendVal@{i}, maskVal@{i}.a);
                @end
            @end
        @end

        @if(o_alpha) 
            vec4 texel;
        @else 
            vec3 texel;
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
                        texel.a = WRAP_MUL(texel.a);
                    @else
                        texel.a = WRAP(texel.a, -0.51, 1.51);
                    @end
                @end

                @if(o_c[c][0][2] == SHADER_COMBINED)
                    texel.rgb = WRAP_MUL(texel.rgb);
                @else
                    texel.rgb = WRAP(texel.rgb, -0.51, 1.51);
                @end
            @end

            @if(!o_color_alpha_same[c] && o_alpha)
                texel = vec4(@{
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

        texel = WRAP(texel, -0.51, 1.51);
        texel = clamp(texel, 0.0, 1.0);
        // TODO discard if alpha is 0?
        @if(o_fog)
            @if(o_alpha)
                texel = vec4(mix(texel.rgb, vFog.rgb, vFog.a), texel.a);
            @else
                texel = mix(texel, vFog.rgb, vFog.a);
            @end
        @end

        @if(o_texture_edge && o_alpha)
            if (texel.a > 0.19) texel.a = 1.0; else discard;
        @end

        @if(o_alpha && o_noise)
            texel.a *= floor(clamp(random(vec3(floor(gl_FragCoord.xy * noise_scale), float(frame_count))) + texel.a, 0.0, 1.0));
        @end

        @if(o_grayscale)
            float intensity = (texel.r + texel.g + texel.b) / 3.0;
            vec3 new_texel = vGrayscaleColor.rgb * intensity;
            texel.rgb = mix(texel.rgb, new_texel, vGrayscaleColor.a);
        @end

        @if(o_alpha)
            @if(o_alpha_threshold)
                if (texel.a < 8.0 / 256.0) discard;
            @end
            // Depth-only masks preserve colour and coverage. The second output's alpha drives RGB blending.
            @if(o_invisible)
                texel.a = 0.0;
            @end
            // Compose both forced standard RDP blends with their 5-bit factors.
            @if(o_blend_alpha_twice)
                float blend_alpha8 = floor(texel.a * 255.0 + 0.5);
                float blend_weight = floor(blend_alpha8 / 8.0) / 32.0;
                // The final RDP blender bypasses an opaque standard blend; the first never does.
                texel.a = blend_weight * (blend_alpha8 >= 255.0 ? 1.0 : blend_weight);
            @end
            // A final forced standard blend uses 5-bit factors; opaque alpha bypasses it.
            @if(o_standard_blend_alpha_5bit)
                float final_alpha8 = floor(texel.a * 255.0 + 0.5);
                float final_alpha_dither = 0.0;
                @if(o_standard_alpha_dither_pattern)
                    ivec2 blend_pixel = ivec2(floor(vec2(gl_FragCoord.x, framebuffer_height - gl_FragCoord.y) * noise_scale));
                    @if(o_standard_alpha_dither_bayer)
                        const int blend_dither_matrix[16] = int[16](0, 4, 1, 5, 4, 0, 5, 1, 3, 7, 2, 6, 7, 3, 6, 2);
                    @else
                        const int blend_dither_matrix[16] = int[16](0, 6, 1, 7, 4, 2, 5, 3, 3, 5, 2, 4, 7, 1, 6, 0);
                    @end
                    final_alpha_dither = float(blend_dither_matrix[(blend_pixel.y & 3) * 4 + (blend_pixel.x & 3)]);
                    @if(o_standard_alpha_dither_invert)
                        final_alpha_dither = 7.0 - final_alpha_dither;
                    @end
                @end
                @if(o_standard_alpha_dither_noise)
                    final_alpha_dither = floor(random(vec3(floor(gl_FragCoord.xy * noise_scale), float(frame_count))) * 8.0);
                @end
                final_alpha8 = min(final_alpha8 + final_alpha_dither, 255.0);
                texel.a = final_alpha8 >= 255.0 ? 1.0 : floor(final_alpha8 / 8.0) / 32.0;
            @end
            @if(o_rgba16_blend_store)
                // Read the target in primitive order and store five colour bits after each blend, as the RDP does
                // before the next primitive reads it (default.shader.metal).
                vec3 rgba16_dither = vec3(0.0);
                @if(o_rgba16_dither_pattern)
                    ivec2 store_pixel = ivec2(floor(gl_FragCoord.xy * noise_scale));
                    @if(o_rgba16_dither_bayer)
                        const int store_matrix[16] = int[16](0, 4, 1, 5, 4, 0, 5, 1, 3, 7, 2, 6, 7, 3, 6, 2);
                    @else
                        const int store_matrix[16] = int[16](0, 6, 1, 7, 4, 2, 5, 3, 3, 5, 2, 4, 7, 1, 6, 0);
                    @end
                    rgba16_dither = vec3(float(store_matrix[(store_pixel.y & 3) * 4 + (store_pixel.x & 3)]));
                @end
                @if(o_rgba16_dither_noise)
                    int store_noise = int(floor(random(vec3(floor(gl_FragCoord.xy * noise_scale), float(frame_count))) * 512.0));
                    rgba16_dither = vec3(float(store_noise & 7), float((store_noise >> 3) & 7), float((store_noise >> 6) & 7));
                @end
                vec3 memory8 = floor(clamp(@{vOutColor}.rgb, 0.0, 1.0) * 255.0 + 0.5);
                vec3 memory5 = floor(memory8 / 8.0) * 8.0;
                @if(o_rgba16_dither_enabled)
                    memory5 = min(vec3(248.0), memory5 + step(rgba16_dither + 1.0, memory8 - memory5) * 8.0);
                @end
                vec3 source8 = floor(clamp(texel.rgb, 0.0, 1.0) * 255.0 + 0.5);
                vec3 blended8 = floor(source8 * texel.a + memory5 * (1.0 - texel.a));
                vec3 stored5 = floor(blended8 / 8.0) * 8.0;
                @if(o_rgba16_dither_enabled)
                    stored5 = min(vec3(248.0), stored5 + step(rgba16_dither + 1.0, blended8 - stored5) * 8.0);
                @end
                texel = vec4(stored5 / 255.0, 1.0);
            @end
            @if(dual_source)
                // PORT: the alpha written is the N64 coverage bit: 1 for every drawn pixel, kept (0) for o_invisible
                // draws; the blend alpha goes to the second output (as default.shader.metal)
                @if(o_invisible)
                    @{vOutColor} = vec4(texel.rgb, 0.0);
                @else
                    @{vOutColor} = vec4(texel.rgb, 1.0);
                @end
                vOutColor1 = vec4(0.0, 0.0, 0.0, texel.a);
            @else
                @{vOutColor} = texel;
            @end
        @else
            @{vOutColor} = vec4(texel, 1.0);
        @end

        @if(srgb_mode)
            @{vOutColor} = fromLinear(@{vOutColor});
        @end

        @if(o_prim_depth)
            gl_FragDepth = prim_depth;
        @end
    }
@end
