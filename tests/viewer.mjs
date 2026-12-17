// Run the offline viewer logic with minimal DOM and canvas stand-ins.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
const source=fs.readFileSync(process.argv[2] || "figures/demo.html","utf8");
const json=source.match(/<script id="data" type="application\/json">([\s\S]+?)<\/script>/)[1];
const code=source.match(/<script>([\s\S]+?)<\/script>/)[1];
const data=JSON.parse(json);
const context=new Proxy({},{get:(target,name)=>(...args)=>{
    for(const n of args) if(typeof n==="number")assert.ok(Number.isFinite(n));
}});
const nodes={};
for(const id of source.matchAll(/ id="([\w]+)"/g))nodes[id[1]]={
 value:"0",clientWidth:540,clientHeight:300,textContent:id[1]==="data"?json:"",
 replaceChildren(...items){this.items=items},getContext(){return context},
 stepDown(){this.value=Number(this.value)-1},stepUp(){this.value=Number(this.value)+1},
 getBoundingClientRect(){return {left:0,width:this.clientWidth}}
};
vm.runInNewContext(code,{window:{devicePixelRatio:2,addEventListener(){}},
 document:{getElementById:id=>nodes[id]},Option:class{constructor(text,value){this.value=value}}});
let n=0, correct=0, tracks=0;
for(const [movie,entries] of Object.entries(data)){
 nodes.movie.value=movie;nodes.movie.onchange();
 for(const [t,[frame,k,g,p,x,y]] of Object.entries(entries)){
  tracks++;
  for(const values of [k,g,p,x,y]) assert.equal(values.length,frame.length);
  n+=frame.length;correct+=g.filter((v,i)=>v===k[i]).length;
  assert.ok(p.every(v=>v>=0&&v<=1));
  if(tracks%70===1||t===Object.keys(entries)[0]){
   nodes.track.value=t;nodes.track.onchange();
   nodes.zoom.value="30";nodes.zoom.onchange();
   nodes.pos.value=0;nodes.pos.oninput();
   assert.ok(nodes.readout.innerHTML.includes("Frame "+frame[0]+"<"));
   nodes.next.onclick();nodes.prev.onclick();
   nodes.counts.onpointerdown({currentTarget:nodes.counts,clientX:320});
   nodes.counts.clientWidth=240;nodes.zoom.value="0";nodes.zoom.onchange();
  }
 }
}
if(tracks===1412){assert.equal(n,1109999);assert.equal(correct,622313)}
console.log(tracks+" tracks, "+n+" positions, "+correct+" exact. Control and canvas checks passed.");
