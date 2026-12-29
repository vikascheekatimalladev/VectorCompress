// All numerical work and file parsing runs off the UI thread on this device.
let engine, cached;
async function start(){
  const {loadPyodide}=await import("https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs");
  const py=await loadPyodide();
  const [zip]=await Promise.all([fetch('./vectorcompress.zip').then(r=>r.arrayBuffer()),py.loadPackage(["numpy","pillow"])]);
  py.unpackArchive(zip,'zip');
  py.runPython(`
from storage.vcomp import read_model
from storage.recovery import split
import numpy as np
from storage.lossless import encode as encode_lossless, encode_pixels, LosslessModel
from storage.serializer import serialize_vcomp
from core.images import read_image
from core.svd_engine import fit_svd
def prepare():
    global src,spec
    src=read_image(bytes(payload.to_py()),filename)
    n=min(src.frame.pixels.shape[:2])
    spec=fit_svd(src.frame,"Randomized" if n>384 else "Exact",min(128,n))
def encode(q):
    k=max(1,round(min(128,spec.limit)*(q/100)**3))
    data=serialize_vcomp(src,spec,k,"float32")
    return [data,read_model(data).decode().png()]
def lossless():
    if jpeg_width:
        # Different JPEG implementations may round or upsample chroma differently.
        # Use the browser's full-resolution decoded RGB as the reference for JPEG.
        rgba=np.frombuffer(payload.to_py(),dtype=np.uint8).reshape(-1,jpeg_width,4)
        if not np.all(rgba[:,:,3]==255):
            raise ValueError("Unexpected transparency in JPEG.")
        data=encode_pixels(rgba[:,:,:3],"RGB")
    else:
        data=encode_lossless(bytes(payload.to_py()))
    # Decode the serialized download and verify the pixel checksum before release.
    return [data,read_model(data).decode().png()]
def unpack():
    data, record=split(bytes(payload.to_py()))
    model=read_model(data)
    png=model.decode().png()
    if isinstance(model,LosslessModel):
        return [png,b"v4"]
    if record is not None:
        return [png,data,record]
    return [png]
`);
  return py;
}
let queue=Promise.resolve();
self.onmessage=({data:m})=>{
 queue=queue.then(async()=>{
   let py;
   try{
     py=await (engine??=start());
     if(m.open || m.lossless || m.key!==cached){
       py.globals.set("payload",new Uint8Array(m.data));
       if(!m.open && !m.lossless){
         cached=null;
         py.globals.set('filename',m.name);
         py.runPython('prepare()');
         cached=m.key;
       }
     }
     py.globals.set("q",m.q);
     py.globals.set("jpeg_width",m.jpegWidth||0);
     const answer=py.runPython(m.open?'unpack()':m.lossless?'lossless()':'encode(q)');
     const output=answer.toJs().map(a=>new Uint8Array(a));
     answer.destroy();
     postMessage({id:m.id,output},output.map(a=>a.buffer));
   }catch(e){
     let error;
     if(!py){
       console.error(e); engine=null;
       error='The file tools couldn’t load. Check your connection and try again.';
     }else if(m.open){
       error='Unable to verify this file. Choose a valid, unchanged .vcomp download.';
     }else if(m.lossless){
       error=String(e).includes('16-bit samples')?'This PNG uses 16-bit samples. Lossless mode requires an 8-bit image.':'Couldn’t verify a lossless copy. Try a still 8-bit JPG, PNG or WebP up to 16 megapixels.';
     }else error='Try a smaller image size or a different format.';
     postMessage({id:m.id,error});
   }finally{
     if(py?.globals.has('payload'))py.globals.delete('payload');
   }
 });
};
