const fs=require('fs'),path=require('path');
const d=require('docx');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,WidthType,ShadingType,AlignmentType,ImageRun,BorderStyle,LevelFormat,HeadingLevel,Footer,PageNumber,VerticalAlign}=d;
const FONT="맑은 고딕";
const base=path.dirname(process.argv[2]);
const lines=fs.readFileSync(process.argv[2],'utf8').split('\n');
const PAGEW=11906, MARG=1134, CW=PAGEW-2*MARG; // A4, 2cm margins
function runs(text,opt={}){
  const out=[];const parts=text.split(/(\*\*[^*]+\*\*)/);
  for(const p of parts){ if(!p) continue;
    if(p.startsWith('**')&&p.endsWith('**')) out.push(new TextRun({text:p.slice(2,-2),bold:true,font:FONT,size:opt.size}));
    else out.push(new TextRun({text:p,font:FONT,size:opt.size,bold:opt.bold}));}
  return out;}
const border={style:BorderStyle.SINGLE,size:4,color:"999999"};
const borders={top:border,bottom:border,left:border,right:border};
function caption(t){return new Paragraph({children:[new TextRun({text:t,bold:true,font:FONT,size:19})],spacing:{before:160,after:60},keepNext:true});}
function table(rows,ws){
  const tot=ws.reduce((a,b)=>a+b,0);const cw=ws.map(w=>Math.floor(w/tot*CW));cw[cw.length-1]+=CW-cw.reduce((a,b)=>a+b,0);
  return new Table({width:{size:CW,type:WidthType.DXA},columnWidths:cw,rows:rows.map((r,i)=>new TableRow({tableHeader:i===0,cantSplit:true,children:r.map((c,j)=>new TableCell({borders,width:{size:cw[j],type:WidthType.DXA},margins:{top:30,bottom:30,left:70,right:70},verticalAlign:VerticalAlign.CENTER,shading:i===0?{fill:"E8EEF5",type:ShadingType.CLEAR,color:"auto"}:undefined,children:[new Paragraph({keepNext:i<=1||(i<rows.length-1&&rows.length<=5),children:runs(c,{size:17,bold:i===0}),spacing:{before:0,after:0,line:230,lineRule:'exact'}})]}))}))});}
function img(p,wcm){const buf=fs.readFileSync(p);const w=buf.readUInt32BE(16),h=buf.readUInt32BE(20);const wpx=wcm/2.54*96;return new ImageRun({type:'png',data:buf,transformation:{width:Math.round(wpx),height:Math.round(wpx*h/w)}});}
const kids=[];let i=0;
while(i<lines.length){const L=lines[i];
  if(L.startsWith('# ')){kids.push(new Paragraph({children:[new TextRun({text:L.slice(2),bold:true,font:FONT,size:32})],alignment:AlignmentType.CENTER,spacing:{before:0,after:80}}));i++;continue;}
  if(L.startsWith('@@SUB ')){kids.push(new Paragraph({children:[new TextRun({text:L.slice(6),font:FONT,size:22,color:"555555"})],alignment:AlignmentType.CENTER,spacing:{after:200}}));i++;continue;}
  if(L.startsWith('## ')){kids.push(new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun({text:L.slice(3)})]}));i++;continue;}
  if(L.startsWith('### ')){kids.push(new Paragraph({heading:HeadingLevel.HEADING_2,children:[new TextRun({text:L.slice(4)})]}));i++;continue;}
  if(L.startsWith('@@TABLE ')){const [cap,wspec]=L.slice(8).split('|');const ws=wspec.slice(2).split(',').map(Number);i++;
    const rows=[];while(i<lines.length&&lines[i].startsWith('|')){const r=lines[i].trim().slice(1,-1).split('|').map(s=>s.trim());if(!/^-+$/.test(r[0].replace(/:/g,'')))rows.push(r);i++;}
    kids.push(caption(cap));kids.push(table(rows,ws));kids.push(new Paragraph({children:[],spacing:{after:60}}));continue;}
  if(L.startsWith('@@FIG ')){const [p,w,cap]=L.slice(6).split('|');kids.push(new Paragraph({children:[img(p,+w),new TextRun({text:cap,font:FONT,size:18,bold:true,break:1})],alignment:AlignmentType.CENTER,spacing:{before:120,after:160}}));i++;continue;}
  if(L.startsWith('@@FIG2 ')){const [p1,p2,c1,c2]=L.slice(7).split('|');const half=Math.floor(CW/2);const nb={style:BorderStyle.NONE,size:0,color:"FFFFFF"};const nbs={top:nb,bottom:nb,left:nb,right:nb};
    const cell=(p,c)=>new TableCell({borders:nbs,width:{size:half,type:WidthType.DXA},verticalAlign:VerticalAlign.BOTTOM,margins:{left:60,right:60},children:[new Paragraph({children:[img(p,6.0)],alignment:AlignmentType.CENTER}),new Paragraph({children:[new TextRun({text:c,font:FONT,size:17,bold:true})],spacing:{before:60}})]});
    kids.push(new Table({width:{size:half*2,type:WidthType.DXA},columnWidths:[half,half],rows:[new TableRow({children:[cell(p1,c1),cell(p2,c2)]})]}));kids.push(new Paragraph({children:[],spacing:{after:100}}));i++;continue;}
  if(L.startsWith('@@REF ')){kids.push(new Paragraph({children:runs(L.slice(6),{size:18}),indent:{left:360,hanging:360},spacing:{after:40}}));i++;continue;}
  if(L.startsWith('- ')){kids.push(new Paragraph({numbering:{reference:'b',level:0},children:runs(L.slice(2)),spacing:{after:40,line:300,lineRule:'exact'}}));i++;continue;}
  if(L.trim()===''){i++;continue;}
  kids.push(new Paragraph({children:runs(L),spacing:{after:100,line:300,lineRule:'exact'},alignment:AlignmentType.BOTH}));i++;}
const doc=new Document({
  styles:{default:{document:{run:{font:FONT,size:21}}},
    paragraphStyles:[
      {id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:FONT,size:28,bold:true,color:"1F3864"},paragraph:{spacing:{before:300,after:120},keepNext:true,outlineLevel:0}},
      {id:"Heading2",name:"Heading 2",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:FONT,size:23,bold:true},paragraph:{spacing:{before:180,after:80},keepNext:true,outlineLevel:1}}]},
  numbering:{config:[{reference:'b',levels:[{level:0,format:LevelFormat.BULLET,text:'•',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:400,hanging:260}}}}]}]},
  sections:[{properties:{page:{size:{width:PAGEW,height:16838},margin:{top:MARG,bottom:MARG,left:MARG,right:MARG}}},
    footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:FONT,size:18})]})]})},
    children:kids}]});
Packer.toBuffer(doc).then(b=>fs.writeFileSync(process.argv[3],b));
