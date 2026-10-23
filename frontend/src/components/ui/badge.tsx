import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center rounded-none border px-2 py-0.5 text-[11px] font-medium tracking-wide transition-colors",
  {
    variants: {
      variant: {
        default:
          "border-[#0078d7] bg-[#0078d7]/20 text-[#60cdff]",
        secondary:
          "border-[#3e3e3e] bg-[#2a2a2a] text-[#d4d4d4]",
        success:
          "border-[#107c41] bg-[#107c41]/20 text-[#57d983]",
        warning:
          "border-[#d83b01] bg-[#d83b01]/20 text-[#ffaa72]",
        destructive:
          "border-[#e81123] bg-[#e81123]/20 text-[#ff7883]",
        outline:
          "border-[#3e3e3e] bg-transparent text-[#cccccc]",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <div className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}

export { Badge, badgeVariants };
