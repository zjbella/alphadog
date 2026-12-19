// Runs inside a dedicated worker. Only the policy and value network is exported.
const P = 361, PASS = P
const around = Array.from({length:P}, (_,i) => [
  i>=19 ? i-19 : -1, i<342 ? i+19 : -1,
  i%19 ? i-1 : -1, i%19<18 ? i+1 : -1
].filter(j => j>=0))

function start(){
  return {cells:new Int8Array(P), turn:1, ply:0, passes:0, last:PASS, ko:-1}
}
function over(b){return b.passes>=2 || b.ply>=722}

// Reuse a single flood fill per connected group on each immutable board.
function groups(b){
  if(b.groups)return b.groups
  const out = Array(P)
  for(let i=0;i<P;i++){
    if(out[i])continue
    const color=b.cells[i], points=[i], border=new Set()
    const g={points,border}
    out[i]=g
    for(const j of points){
      for(const k of around[j]){
        if(b.cells[k]!==color)border.add(k)
        else if(!out[k]){points.push(k); out[k]=g}
      }
    }
    g.liberties=0
    for(const j of border)if(!b.cells[j])g.liberties++
  }
  b.groups=out
  return out
}
function score(b){
  const gs=groups(b)
  let s=-7.5
  for(let i=0;i<P;i++){
    if(b.cells[i]){s+=b.cells[i];continue}
    const g=gs[i]
    if(g.points[0]!==i)continue
    let black=false, white=false
    for(const j of g.border){
      if(b.cells[j]===1)black=true
      else white=true
    }
    s+=(Number(black)-Number(white))*g.points.length
  }
  return s
}
function move(b,a){
  const cells=b.cells.slice(), us=b.turn
  const next={cells,turn:-us,ply:b.ply+1,passes:0,last:a,ko:-1}
  if(a===PASS){next.passes=b.passes+1;return next}
  const gs=groups(b)
  cells[a]=us
  let taken=0, single=-1
  for(const j of around[a]){
    if(cells[j]===-us && gs[j].liberties===1){
      for(const k of gs[j].points){cells[k]=0;taken++;single=k}
    }
  }
  if(taken===1){
    const own=groups(next)[a]
    if(own.points.length===1 && own.liberties===1)next.ko=single
  }
  return next
}
function legalAt(b,a){
  if(b.cells[a] || b.ko===a)return false
  const gs=groups(b), us=b.turn
  for(const j of around[a]){
    if(!b.cells[j])return true
    if(b.cells[j]===us){if(gs[j].liberties>1)return true}
    else if(gs[j].liberties===1)return true
  }
  return false
}
function groupLibPts(b,g){
  const pts=[]
  for(const j of g.border)if(!b.cells[j])pts.push(j)
  return pts
}
function ladderEscaperEscapes(b,target,escColor,depth,state){
  if(b.cells[target]!==escColor)return false
  const gs=groups(b), g=gs[target]
  if(g.liberties>=2)return true
  if(depth<=0 || state.budget<=0)return true
  // Counter-capture check on adjacent 1-liberty hunter groups.
  const seen=new Set()
  for(const s of g.points){
    for(const nb of around[s]){
      if(b.cells[nb]===-escColor){
        const eg=gs[nb]
        if(eg.liberties===1 && !seen.has(eg)){
          seen.add(eg)
          const cap=groupLibPts(b,eg)[0]
          if(cap!==undefined && legalAt(b,cap)){
            state.budget--
            const nb2=move(b,cap), ng=groups(nb2)[target]
            if(ng && nb2.cells[target]===escColor){
              if(ng.liberties>=3)return true
              if(ng.liberties===2 && !ladderHunterWins(nb2,target,escColor,depth-1,state))return true
            }
          }
        }
      }
    }
  }
  const lib=groupLibPts(b,g)[0]
  if(lib===undefined || !legalAt(b,lib))return false
  state.budget--
  const nb=move(b,lib), ng=groups(nb)[target]
  if(!ng || nb.cells[target]!==escColor || ng.liberties<=1)return false
  if(ng.liberties>=3)return true
  return !ladderHunterWins(nb,target,escColor,depth-1,state)
}
function ladderHunterWins(b,target,escColor,depth,state){
  if(b.cells[target]!==escColor)return true
  const g=groups(b)[target]
  if(g.liberties<=1)return true
  if(g.liberties>=3)return false
  if(depth<=0 || state.budget<=0)return false
  const cands=groupLibPts(b,g)
  if(cands.length<2)return true
  const s0=around[cands[0]].reduce((a,j)=>a+(!b.cells[j]?1:0),0)
  const s1=around[cands[1]].reduce((a,j)=>a+(!b.cells[j]?1:0),0)
  if(s1>s0){const t=cands[0];cands[0]=cands[1];cands[1]=t}
  for(const m of cands){
    if(!legalAt(b,m))continue
    state.budget--
    const nb=move(b,m), ngs=groups(nb)
    if(nb.cells[target]!==escColor)return true
    if(ngs[m].liberties<=1)continue
    if(!ladderEscaperEscapes(nb,target,escColor,depth-1,state))return true
    if(state.budget<=0)return false
  }
  return false
}
function isDeadLadderMove(b,a){
  const us=b.turn, nb=move(b,a), ng=groups(nb)[a]
  if(!ng || ng.liberties!==2)return false
  return ladderHunterWins(nb,a,us,44,{budget:64})
}
function features(b,deadOut){
  const x=new Float32Array(11*P), gs=groups(b), us=b.turn
  for(let i=0;i<P;i++){
    x[i]=b.cells[i]===us
    x[P+i]=b.cells[i]===-us
    x[2*P+i]=b.last===i
    x[3*P+i]=b.ko===i
    x[4*P+i]=us===1
    x[5*P+i]=b.passes>0
    if(b.cells[i] || b.ko===i)continue
    let empty=0, connected=false, capture=false, adjAtari=false, eye=true
    for(const j of around[i]){
      if(b.cells[j]!==us)eye=false
      if(!b.cells[j])empty++
      else if(b.cells[j]===us){
        if(gs[j].liberties>1)connected=true
        if(gs[j].liberties===1)adjAtari=true
      }else if(gs[j].liberties===1)capture=true
    }
    if(eye){
      let bad=0
      for(const dx of [-1,1])for(const dy of [-1,1]){
        const col=i%19+dx, row=Math.floor(i/19)+dy
        if(col>=0 && col<19 && row>=0 && row<19 && b.cells[row*19+col]===-us)bad++
      }
      eye=bad<(around[i].length===4?2:1)
    }
    const legal=empty>0 || connected || capture
    x[6*P+i]=legal
    x[7*P+i]=capture
    let escape=false
    if(legal && adjAtari){
      const nb=move(b,i), nlibs=groups(nb)[i].liberties
      if(nlibs>=2){
        const dead=(nlibs===2) && isDeadLadderMove(b,i)
        if(dead){if(deadOut)deadOut[i]=1}
        else escape=true
      }
    }
    x[8*P+i]=escape
    x[9*P+i]=eye
    x[10*P+i]=empty>=2
  }
  return x
}

// W contains float32 parameters with the BatchNorm layers folded into convolution.
function linear(x,layer,relu=false){
  const [w,b]=layer, y=b.slice()
  for(let i=0;i<b.length;i++){
    let v=b[i]
    for(let j=0;j<x.length;j++)v+=x[j]*w[i*x.length+j]
    y[i]=relu?Math.max(0,v):v
  }
  return y
}
function applyGlobal(h,fc){
  const C=h.length/P, g=new Float32Array(2*C)
  for(let c=0;c<C;c++){
    let sum=0, mx=-Infinity
    const base=c*P
    for(let i=0;i<P;i++){
      const v=h[base+i]
      sum+=v
      if(v>mx)mx=v
    }
    g[c]=sum/P
    g[C+c]=mx
  }
  const bias=linear(g,fc), out=new Float32Array(h.length)
  for(let c=0;c<C;c++){
    const b=bias[c], base=c*P
    for(let i=0;i<P;i++)out[base+i]=Math.max(0,h[base+i]+b)
  }
  return out
}
function infer(x){
  let h=conv(x,W.stem)
  for(let bi=0;bi<W.blocks.length;bi++){
    const [layer1,layer2]=W.blocks[bi]
    h=conv(conv(h,layer1),layer2,h)
    if(bi===0 && W.global_fc)h=applyGlobal(h,W.global_fc)
  }
  const hPol=W.policy_global?applyGlobal(h,W.policy_global):h
  const logits=new Float32Array(P+1).fill(W.policy[1][0])
  const avg=new Float32Array(h.length/P)
  for(let c=0;c<avg.length;c++){
    let sum=0
    for(let i=0;i<P;i++){
      sum+=h[c*P+i]
      logits[i]+=hPol[c*P+i]*W.policy[0][c]
    }
    avg[c]=sum/P
  }
  logits[P]=linear(avg,W.skip)[0]
  return [logits,Math.tanh(linear(linear(avg,W.hidden,true),W.value)[0])]
}

function isOpen5x5(cells,i){
  const r0=Math.floor(i/19), c0=i%19
  const rMin=Math.max(0,r0-2), rMax=Math.min(18,r0+2)
  const cMin=Math.max(0,c0-2), cMax=Math.min(18,c0+2)
  for(let r=rMin;r<=rMax;r++)
    for(let c=cMin;c<=cMax;c++)
      if(cells[r*19+c])return false
  return true
}
function safeAtari(b,i){
  const gs=groups(b)
  if(!around[i].some(j=>b.cells[j]===-b.turn && gs[j].liberties===2))return false
  return groups(move(b,i))[i].liberties>=2
}
function expand(b){
  const deadLadder=new Uint8Array(P)
  const x=features(b,deadLadder), [p,value]=infer(x)
  const finish=b.passes && score(b)*b.turn>0
  const antiPlies=W.anti_attach_plies||0
  // Keep this schedule aligned with Layout::bias in mcts19.cpp.
  const spread=Math.max(0,Math.min(1,(b.ply-14)/12,(112-b.ply)/52))
  let count=0
  for(let i=0;i<P;i++){
    if(finish || !x[6*P+i] || x[9*P+i])p[i]=-Infinity
    else{
      count++
      if(b.ply<W.plies){
        const scale=1-b.ply/W.plies
        if(W.opening_edge && W.opening_open){
          p[i]+=scale*(W.opening_edge[i]+(isOpen5x5(b.cells,i)?W.opening_open[i]:0))
        }else{
          p[i]+=scale*W.opening[i]
        }
      }
      if(b.ply<antiPlies && !x[7*P+i] && !x[8*P+i]){
        let adjEnemy=false
        for(const j of around[i])if(b.cells[j]===-b.turn){adjEnemy=true;break}
        if(adjEnemy)p[i]-=2.5*(1-b.ply/antiPlies)
      }
      if(spread>0 && !x[7*P+i] && !x[8*P+i]){
        const r=Math.floor(i/19), c=i%19, edge=Math.min(r,c,18-r,18-c)
        if(edge>=2 && edge<=5 && isOpen5x5(b.cells,i))p[i]+=2.5*spread
        if(b.last<P && Math.abs(r-Math.floor(b.last/19))<=2 &&
           Math.abs(c-b.last%19)<=2 && !safeAtari(b,i))p[i]-=3*spread
      }
      if(deadLadder[i])p[i]-=3.5
    }
  }
  if(!b.passes && count && b.ply<400)p[P]=-Infinity
  const max=Math.max(...p)
  let total=0
  for(let i=0;i<=P;i++)total+=(p[i]=Math.exp(p[i]-max))
  for(let i=0;i<=P;i++)p[i]/=total
  return {b,p,value,n:new Uint16Array(P+1),w:new Float32Array(P+1),children:[],total:0,sum:0}
}
function simulate(node){
  let best=-Infinity, a=0
  const fpu=node.total?node.sum/node.total:node.value
  const exploration=2*Math.sqrt(1+node.total)
  for(let i=0;i<=P;i++){
    if(!node.p[i])continue
    const n=node.n[i], q=n?node.w[i]/n:fpu
    const u=q+exploration*node.p[i]/(1+n)
    if(u>best){best=u;a=i}
  }
  let v
  if(node.children[a])v=-simulate(node.children[a])
  else{
    const child=move(node.b,a)
    if(over(child))v=Math.sign(score(child))*node.b.turn
    else{
      node.children[a]=expand(child)
      v=-node.children[a].value
    }
  }
  node.n[a]++
  node.w[a]+=v
  node.total++
  node.sum+=v
  return v
}
function play({moves,sims}){
  let b=start(), visits=0, rate=0
  for(const a of moves){
    if(over(b) || !Number.isInteger(a) || a<0 || a>P || (a!==PASS && !legalAt(b,a)))
      throw Error('非法棋谱')
    b=move(b,a)
  }
  if(sims && !over(b)){
    const root=expand(b)
    for(let i=0;i<sims;i++)simulate(root)
    let a=0
    for(let i=1;i<=P;i++)if(root.n[i]>root.n[a] ||
      (root.n[i]===root.n[a] && root.p[i]>root.p[a]))a=i
    visits=root.n[a]
    rate=(root.w[a]/visits+1)/2
    b=move(b,a)
    moves=moves.concat(a)
  }
  const legal=over(b)?'0'.repeat(P):features(b).subarray(6*P,7*P).join('')
  return {moves,board:Array.from(b.cells,c=>c===1?'B':c===-1?'W':'.').join(''),
          score:score(b),visits,rate,over:over(b),legal,model:'latest',step:W.step}
}
self.onmessage=event=>{
  try{self.postMessage(play(event.data))}
  catch(error){self.postMessage({error:error.message})}
}
