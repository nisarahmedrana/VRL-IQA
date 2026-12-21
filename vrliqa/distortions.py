"""Approximate simulators for the 33 categories in Table 1.

The paper does not publish severity values; schedules below are reconstruction
choices, not recovered original parameters. Images remain RGB uint8 and same size.
"""
from io import BytesIO
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

NAMES = (
    "jpeg", "jpeg2000", "white_noise", "chrominance_noise", "monochromatic_noise",
    "impulse_noise", "multiplicative_noise", "denoise_white", "denoise_chrominance",
    "denoise_monochromatic", "denoise_impulse", "denoise_multiplicative",
    "gaussian_blur", "lens_blur", "motion_blur", "brighten", "darken",
    "mean_shift", "unsharp_mask", "contrast_change", "contrast_stretching",
    "jitter", "non_eccentricity_patch", "pixelate", "quantization",
    "color_block", "color_diffusion", "color_shift", "color_quantization",
    "color_saturation_hsv", "color_saturation_lab", "jpeg_noisy", "jpeg2000_noisy",
)
from .images import as_uint8

def _compress(im, fmt, level):
    buf = BytesIO()
    image = Image.fromarray(as_uint8(im))
    if fmt == "JPEG":
        image.save(buf, format=fmt, quality=(85, 55, 30, 15, 5)[level-1], subsampling=2)
    else:
        image.save(buf, format=fmt, quality_mode="rates",
                   quality_layers=[(5, 12, 25, 45, 80)[level-1]])
    buf.seek(0)
    with Image.open(buf) as out:
        return np.asarray(out.convert("RGB"), dtype=np.float64)/255

def _ycbcr(x):
    return np.asarray(Image.fromarray(as_uint8(x)).convert("YCbCr"), dtype=float)/255

def _rgb(y):
    return np.asarray(Image.fromarray(as_uint8(y), mode="YCbCr").convert("RGB"), dtype=float)/255

def _lab(x):
    linear = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]]).T
    t = xyz / [.95047,1.,1.08883]
    d = 6/29
    f = np.where(t > d**3, np.cbrt(t), t/(3*d*d)+4/29)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]), 200*(f[...,1]-f[...,2])], axis=-1)

def _from_lab(lab):
    fy = (lab[...,0]+16)/116
    f = np.stack([fy+lab[...,1]/500, fy, fy-lab[...,2]/200], axis=-1)
    d = 6/29
    xyz = np.where(f > d, f**3, 3*d*d*(f-4/29))*[.95047,1.,1.08883]
    rgb = xyz @ np.array([[3.2404542,-1.5371385,-.4985314],[-.9692660,1.8760108,.0415560],[.0556434,-.2040259,1.0572252]]).T
    return np.clip(np.where(rgb <= .0031308, 12.92*rgb, 1.055*np.maximum(rgb,0)**(1/2.4)-.055),0,1)

def _otsu_quantize(channel, count):
    """Multi-level Otsu via dynamic programming over an 8-bit histogram."""
    a = as_uint8(channel)
    hist = np.bincount(a.ravel(), minlength=256).astype(float)
    if np.count_nonzero(hist) <= count:
        return channel
    p = np.r_[0., hist.cumsum()]
    m = np.r_[0., (hist*np.arange(256)).cumsum()]
    q = np.r_[0., (hist*np.arange(256)**2).cumsum()]
    w = p[None,1:] - p[:-1,None]
    s = m[None,1:] - m[:-1,None]
    sq = q[None,1:] - q[:-1,None]
    costs = np.where(w>0, sq - s*s/np.maximum(w,1), np.inf)
    dp = np.full((count+1, 257),np.inf)
    back = np.zeros((count+1,257), dtype=int)
    dp[0,0] = 0
    for k in range(1,count+1):
        for end in range(k,257):
            cand = dp[k-1,:end] + costs[:end,end-1]
            j = int(np.argmin(cand))
            dp[k,end], back[k,end] = cand[j],j
    lut = np.zeros(256)
    end = 256
    for k in range(count,0,-1):
        start = back[k,end]
        lut[start:end] = (m[end]-m[start])/max(p[end]-p[start],1)/255
        end = start
    return lut[a]

def distort(image, distortion, level, rng=None, denoiser=None):
    if isinstance(distortion,str):
        distortion = NAMES.index(distortion)+1
    if not 1 <= distortion <= 33 or not 1 <= level <= 5:
        raise ValueError("Distortion ID must be 1..33 and level 1..5")
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Input must be H x W x 3 uint8")
    rng = np.random.default_rng() if rng is None else rng
    x = image.astype(float)/255
    h,w = x.shape[:2]
    l, d = level, distortion
    sigma = (.015,.03,.06,.10,.16)[l-1]
    if d in (1,2):
        y = _compress(x, "JPEG" if d==1 else "JPEG2000",l)
    elif d==3:
        y = x+rng.normal(0,sigma,x.shape)
    elif d in (4,5):
        y = _ycbcr(x)
        if d==4:
            y += rng.normal(0,sigma,y.shape)
        else:
            y[...,0] += rng.normal(0,sigma,(h,w))
        y = _rgb(y)
    elif d==6:
        y=x.copy(); u=rng.random((h,w)); p=(.005,.015,.04,.08,.15)[l-1]
        y[u<p/2]=0; y[u>1-p/2]=1
    elif d==7:
        y=x+x*rng.normal(0,sigma*2,x.shape)
    elif 8<=d<=12:
        if denoiser is None:
            raise ValueError("Distortions 8..12 require a trained DnCNN denoiser")
        noisy=distort(image,d-5,l,rng)
        result=denoiser(noisy)
        if result.shape != image.shape or result.dtype != np.uint8:
            raise ValueError("Denoiser must return same-shape RGB uint8")
        return result
    elif d==13:
        y=ndi.gaussian_filter(x,(.5*l,.5*l,0),mode="reflect")
    elif d==14:
        r=l*2; yy,xx=np.mgrid[-r:r+1,-r:r+1]; k=(xx*xx+yy*yy<=r*r).astype(float)
        y=ndi.convolve(x,(k/k.sum())[...,None],mode="reflect")
    elif d==15:
        k=np.zeros((2*l+1,2*l+1)); k[l,:]=1/(2*l+1)
        k=ndi.rotate(k,float(rng.uniform(0,180)),reshape=False,order=1); k/=k.sum()
        y=ndi.convolve(x,k[...,None],mode="reflect")
    elif d in (16,17):
        v=_ycbcr(x); v[...,0]=v[...,0]**((1/(1+.25*l)) if d==16 else (1+.25*l)); y=_rgb(v)
    elif d==18:
        y=x+(.03*l)*(1 if rng.random()<.5 else -1)
    elif d==19:
        y=x+(.5*l)*(x-ndi.gaussian_filter(x,(1.2,1.2,0),mode="reflect"))
    elif d==20:
        a=1+2*l; y=1/(1+np.exp(-a*(x-.5)))
        low=1/(1+np.exp(a/2)); y=(y-low)/(1-2*low)
    elif d==21:
        lo,hi=np.percentile(x,[l*3,100-l*3])
        y=(x-lo)/max(hi-lo,1e-6) if hi>lo else x
    elif d==22:
        yy,xx=np.mgrid[:h,:w].astype(float)
        coords=(yy+rng.uniform(-l,l,(h,w)),xx+rng.uniform(-l,l,(h,w)))
        y=np.stack([ndi.map_coordinates(x[...,c],coords,order=3,mode="reflect") for c in range(3)],-1)
    elif d==23:
        y=x.copy(); side=max(1,min(h,w)//10)
        for _ in range(l*3):
            a,b=int(rng.integers(h-side+1)),int(rng.integers(w-side+1))
            dy,dx=rng.integers(-side,side+1,2)
            aa,bb=np.clip(a+dy,0,h-side),np.clip(b+dx,0,w-side)
            y[a:a+side,b:b+side]=x[aa:aa+side,bb:bb+side]
    elif d==24:
        im=Image.fromarray(image); f=1/(1+2*l)
        y=np.asarray(im.resize((max(1,int(w*f)),max(1,int(h*f))),Image.Resampling.NEAREST).resize((w,h),Image.Resampling.NEAREST))/255
    elif d==25:
        y=np.stack([_otsu_quantize(x[...,c],(32,16,8,4,2)[l-1]) for c in range(3)],-1)
    elif d==26:
        y=x.copy(); side=max(1,min(h,w)//12)
        for _ in range(l*4):
            a,b=int(rng.integers(h-side+1)),int(rng.integers(w-side+1))
            y[a:a+side,b:b+side]=rng.random(3)
    elif d==27:
        v=_lab(x); v[...,1:]=ndi.gaussian_filter(v[...,1:],(2*l,2*l,0),mode="reflect"); y=_from_lab(v)
    elif d==28:
        y=x.copy(); dx,dy=rng.integers(-2*l,2*l+1,2)
        shifted=ndi.shift(x[...,1],(dy,dx),order=1,mode="reflect")
        gray=x.mean(axis=-1)
        gy,gx=np.gradient(gray) if min(h,w)>1 else (np.zeros_like(gray),np.zeros_like(gray))
        mask=np.hypot(gx,gy); mask/=max(mask.max(),1e-8)
        y[...,1]=mask*shifted+(1-mask)*x[...,1]
    elif d==29:
        im=Image.fromarray(image).quantize(colors=(128,64,32,16,8)[l-1],method=Image.Quantize.MEDIANCUT,dither=Image.Dither.FLOYDSTEINBERG)
        y=np.asarray(im.convert("RGB"))/255
    elif d==30:
        hsv=np.asarray(Image.fromarray(image).convert("HSV"),dtype=float)/255
        hsv[...,1]*=1+.4*l; y=np.asarray(Image.fromarray(as_uint8(hsv),mode="HSV").convert("RGB"))/255
    elif d==31:
        v=_lab(x); v[...,1:]*=1+.4*l; y=_from_lab(v)
    else:
        noisy=np.clip(x+rng.normal(0,sigma,x.shape),0,1)
        y=_compress(noisy,"JPEG" if d==32 else "JPEG2000",l)
    return as_uint8(y)
