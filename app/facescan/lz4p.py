"""Pure-Python LZ4 block decompressor (copied from mods/rtts-equipment/render/lz4p.py)."""


def decompress(src, size=None):
    out=bytearray(); i=0; n=len(src)
    while i<n:
        tok=src[i]; i+=1; lit=tok>>4
        if lit==15:
            while True:
                b=src[i]; i+=1; lit+=b
                if b!=255: break
        out+=src[i:i+lit]; i+=lit
        if i>=n: break
        off=src[i]|(src[i+1]<<8); i+=2; ml=tok&15
        if ml==15:
            while True:
                b=src[i]; i+=1; ml+=b
                if b!=255: break
        ml+=4; s=len(out)-off
        for k in range(ml): out.append(out[s+k])
    return bytes(out)
