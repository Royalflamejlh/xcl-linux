RWStructuredBuffer<uint> buf : register(u0);

[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    buf[id.x] = buf[id.x] * 3u + 7u + id.x;
}
