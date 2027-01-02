import { useState, type ReactNode } from "react";

type Point = [number, number];

export function mask(grid: string[], runs: RegExp) {
  return grid.flatMap((row, y) => Array.from(row.matchAll(runs), m =>
    "M" + m.index + " " + y + "h" + m[0].length + "v1H" + m.index + "Z")).join("");
}

export function GridPicker({w,h,label,choose,children,formatCursor}: Readonly<{
  w:number; h:number; label:string; choose:(x:number,y:number)=>void; children:ReactNode;
  formatCursor?:(x:number,y:number)=>string;
}>) {
  const [cursor, setCursor] = useState<Point>();
  return <>
    <svg viewBox={[-1,-1,w+2,h+2].join(" ")} tabIndex={0} role="button" aria-label={label}
      onClick={event => {
        const matrix = event.currentTarget.getScreenCTM();
        if (!matrix) return;
        const p = new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse());
        choose(Math.floor(p.x), Math.floor(p.y));
      }}
      onFocus={() => setCursor([Math.floor(w/2), Math.floor(h/2)])}
      onBlur={() => setCursor(undefined)}
      onKeyDown={event => {
        if (!cursor) return;
        const [x,y] = cursor;
        const directions: Record<string, Point> = { ArrowRight:[1,0], ArrowLeft:[-1,0], ArrowUp:[0,-1], ArrowDown:[0,1] };
        const delta = directions[event.key];
        if (delta) setCursor([Math.max(0, Math.min(w-1, x+delta[0])), Math.max(0, Math.min(h-1, y+delta[1]))]);
        else if (event.key === "Enter" || event.key === " ") choose(x,y);
        else return;
        event.preventDefault();
      }}>
      {children}
      {cursor && <rect x={cursor[0]} y={cursor[1]} width={1} height={1} fill="none" stroke="white" vectorEffect="non-scaling-stroke"/>}
    </svg>
    <output>{cursor && (formatCursor ? formatCursor(...cursor) : <>x {cursor[0]}, y {cursor[1]}</>)}</output>
  </>;
}
