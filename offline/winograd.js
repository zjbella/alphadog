// Winograd F(2x2,3x3): one 4x4 tile produces four output points.
// Tiles use a one-point zero border. Cache filter transforms across search calls.
const filterCache=new WeakMap()
function filterTransform(w,inputs,outputs){
  if(filterCache.has(w))return filterCache.get(w)
  const count=inputs*outputs, transformed=new Float32Array(16*count)
  const tmp=new Float32Array(12)
  for(let f=0;f<count;f++){
    for(let j=0;j<3;j++){
      const i=9*f+j, a=w[i], b=w[i+3], c=w[i+6]
      tmp[j]=a
      tmp[j+3]=(a+b+c)/2
      tmp[j+6]=(a-b+c)/2
      tmp[j+9]=c
    }
    for(let j=0;j<4;j++){
      const a=tmp[3*j], b=tmp[3*j+1], c=tmp[3*j+2], i=4*j*count+f
      transformed[i]=a
      transformed[i+count]=(a+b+c)/2
      transformed[i+2*count]=(a-b+c)/2
      transformed[i+3*count]=c
    }
  }
  filterCache.set(w,transformed)
  return transformed
}

function inputTransform(input,channels){
  const stride=channels*100, v=new Float32Array(16*stride)
  const pad=new Float32Array(22*22), tmp=new Float32Array(16)
  for(let ch=0;ch<channels;ch++){
    for(let y=0;y<19;y++){
      const row=ch*P+y*19
      pad.set(input.subarray(row,row+19),23+22*y)
    }
    for(let y=0;y<10;y++)for(let x=0;x<10;x++){
      for(let j=0;j<4;j++){
        const i=y*44+x*2+j, a=pad[i], b=pad[i+22], c=pad[i+44], d=pad[i+66]
        tmp[j]=a-c
        tmp[j+4]=b+c
        tmp[j+8]=c-b
        tmp[j+12]=b-d
      }
      for(let j=0;j<4;j++){
        const a=tmp[4*j], b=tmp[4*j+1], c=tmp[4*j+2], d=tmp[4*j+3]
        const i=4*j*stride+ch*100+y*10+x
        v[i]=a-c
        v[i+stride]=b+c
        v[i+2*stride]=c-b
        v[i+3*stride]=b-d
      }
    }
  }
  return v
}

function conv(input,layer,skip){
  const [weight,bias]=layer, inputs=input.length/P, outputs=bias.length
  const u=filterTransform(weight,inputs,outputs), v=inputTransform(input,inputs)
  const m=new Float32Array(1600*outputs)
  for(let plane=0;plane<16;plane++)for(let out=0;out<outputs;out++){
    const base=(plane*outputs+out)*100, filter=(plane*outputs+out)*inputs
    for(let tile=0;tile<100;tile+=4){
      let a=0,b=0,c=0,d=0,offset=plane*inputs*100+tile
      for(let k=0;k<inputs;k++,offset+=100){
        const w=u[filter+k]
        a+=w*v[offset]
        b+=w*v[offset+1]
        c+=w*v[offset+2]
        d+=w*v[offset+3]
      }
      m[base+tile]=a
      m[base+tile+1]=b
      m[base+tile+2]=c
      m[base+tile+3]=d
    }
  }
  const result=new Float32Array(outputs*P), stride=100*outputs, tmp=new Float32Array(8)
  for(let ch=0;ch<outputs;ch++){
    for(let y=0;y<10;y++)for(let x=0;x<10;x++){
      for(let j=0;j<4;j++){
        const i=j*stride+ch*100+y*10+x
        const a=m[i], b=m[i+4*stride], c=m[i+8*stride], d=m[i+12*stride]
        tmp[j]=a+b+c
        tmp[j+4]=b-c-d
      }
      for(let row=0;row<2 && 2*y+row<19;row++){
        const i=ch*P+(y*2+row)*19+2*x
        const a=tmp[4*row], b=tmp[4*row+1], c=tmp[4*row+2], d=tmp[4*row+3]
        result[i]=Math.max(0,a+b+c+bias[ch]+(skip?skip[i]:0))
        if(x<9)result[i+1]=Math.max(0,b-c-d+bias[ch]+(skip?skip[i+1]:0))
      }
    }
  }
  return result
}
