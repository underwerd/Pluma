layout(std430,binding=17) readonly buffer Area { GpuAreaLight area[]; };
layout(std430,binding=18) readonly buffer Point { GpuPointLamp points[]; };
layout(std430,binding=19) readonly buffer Spot { GpuSpotLamp spots[]; };
layout(std430,binding=20) readonly buffer Directional { GpuDirectionalLamp suns[]; };
layout(std430,binding=21) readonly buffer Materials { GpuMaterial materials[]; };
layout(std430,binding=22) readonly buffer Sky { float sky[]; };

struct Entry { float probability, threshold; uint other, stack; };
layout(std430,binding=23) buffer Walker { Entry table[]; };

bool hasSky() { return info.counts2.x>0 || any(greaterThan(info.env_light_area.rgb,vec3(0))); }
uint lampCount() { return info.counts0.w+info.counts1.x+info.counts1.y+info.counts1.z+uint(hasSky()); }
float disk() { return BOLT_PI*info.aabb_min_radius.w*info.aabb_min_radius.w; }
