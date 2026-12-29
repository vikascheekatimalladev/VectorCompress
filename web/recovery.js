// Read-only support for older downloads with embedded recovery records.
// The hashes detect accidental changes. They do not authenticate the sender.
const enc = new TextEncoder();
const MAGIC = enc.encode('VCBACK01');
const LIMIT = 32 * 1024 ** 2;
const BAD = 'The recovery data is incomplete or changed. Try the untouched download.';
const check = ok => { if(!ok) throw new Error(BAD); };
const view = a => new DataView(a.buffer,a.byteOffset,a.byteLength);
const match = (a,i,b) => b.every((v,j)=>a[i+j]===v);
const bytes = async blob => new Uint8Array(await blob.arrayBuffer());
function u32(n,little=false){
  const a=new Uint8Array(4);view(a).setUint32(0,n,little);return a;
}
async function hash(blob){
  return new Uint8Array(await crypto.subtle.digest('SHA-256',await blob.arrayBuffer()));
}
export async function fingerprint(blob){
  return (await hash(blob)).join('.');
}
const crcTable=Uint32Array.from({length:256},(_,n)=>{
  for(let i=0;i<8;i++)n=(n>>>1)^((n&1)?0xedb88320:0);
  return n;
});
function crc32(a){
  let n=0xffffffff;
  for(let i=0;i<a.length;i++)n=(n>>>8)^crcTable[(n^a[i])&255];
  return (~n)>>>0;
}
function kind(a){
  if(match(a,0,[255,216,255]))return 'jpg';
  if(match(a,0,[137,80,78,71,13,10,26,10]))return 'png';
  if(match(a,0,enc.encode('RIFF'))&&match(a,8,enc.encode('WEBP')))return 'webp';
  return '';
}
export async function originalFrom(copy,record){
  check(record.length>=77 && record.length<=LIMIT+1100 && match(record,0,MAGIC));
  const end=record.length-64,offset=12+view(record).getUint32(8);
  check(offset>12 && offset<=1036 && offset<end && end-offset<=LIMIT);
  check(match(record,end,await hash(new Blob([record.subarray(0,end)]))));
  check(match(record,end+32,await hash(copy)));
  const data=record.subarray(offset,end);
  const ext=kind(data);
  check(ext);
  let name=new TextDecoder().decode(record.subarray(12,offset))
    .replace(/[\x00-\x1f\x7f/\\:\u202a-\u202e\u2066-\u2069]/g,'_');
  const suffix=name.split('.').pop().toLowerCase();
  if((suffix!=='jpeg'||ext!=='jpg')&&suffix!==ext)name='original.'+ext;
  const file=new File([data],name,{type:ext==='jpg'?'image/jpeg':'image/'+ext});
  const img=new Image(),url=URL.createObjectURL(file);
  try{
    img.src=url;await img.decode();
    check(img.naturalWidth*img.naturalHeight<=16000000);
  }catch{throw new Error(BAD)}finally{URL.revokeObjectURL(url)}
  return file;
}
const pngType=enc.encode('vcOr'),webpType=enc.encode('VCOB');
const MAX_PART=65000;
// JPEG APP15 segments follow the encoder's APP0 header when present.
function firstSegment(a){
  return a[2]===255 && a[3]===224 ? 4+view(a).getUint16(4) : 2;
}
export async function readPicture(file){
  const a=await bytes(file),v=view(a),fmt=kind(a);
  if(fmt==='jpg'){
    const start=firstSegment(a);
    let pos=start,total=0;
    const parts=[];
    while(a[pos]===255 && a[pos+1]===239 && match(a,pos+4,MAGIC)){
      const end=pos+2+v.getUint16(pos+2);
      check(end>pos+16 && end<=a.length && v.getUint32(pos+12)===total && parts.length<520);
      parts.push(a.subarray(pos+16,end));
      total+=end-pos-16;pos=end;
    }
    if(parts.length)return originalFrom(new Blob([a.subarray(0,start),a.subarray(pos)]),await bytes(new Blob(parts)));
  }else if(fmt==='png'){
    for(let p=8;p+12<=a.length;){
      const end=p+8+v.getUint32(p);
      if(match(a,p+4,pngType)){
        check(end+4<=a.length && crc32(a.subarray(p+4,end))===v.getUint32(end));
        return originalFrom(new Blob([a.subarray(0,p),a.subarray(end+4)]),a.subarray(p+8,end));
      }
      p=end+4;
    }
  }else if(fmt==='webp'){
    for(let p=12;p+8<=a.length;){
      const len=v.getUint32(p+4,true),end=p+8+len;
      if(match(a,p,webpType)){
        check(end+len%2===a.length && v.getUint32(4,true)===a.length-8);
        const copy=new Blob([a.subarray(0,4),u32(p-8,true),a.subarray(8,p)]);
        return originalFrom(copy,a.subarray(p+8,end));
      }
      p=end+len%2;
    }
  }
  return null;
}
