import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center whitespace-nowrap rounded-none text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#0078d7] disabled:pointer-events-none disabled:opacity-40 cursor-pointer active:translate-y-[1px]",
  {
    variants: {
      variant: {
        default:
          "bg-[#0078d7] text-white hover:bg-[#1988e5] active:bg-[#0063b1] border border-[#0078d7]",
        destructive:
          "bg-[#e81123] text-white hover:bg-[#f12b3c] active:bg-[#c90e1d] border border-[#e81123]",
        outline:
          "border border-[#3e3e3e] bg-[#222222] hover:bg-[#2c2c2c] hover:border-[#606060] text-[#f0f0f0]",
        secondary:
          "bg-[#2d2d2d] text-[#f5f5f5] hover:bg-[#383838] border border-[#3e3e3e]",
        ghost:
          "hover:bg-[#262626] text-[#cccccc] hover:text-white border border-transparent",
        link:
          "text-[#0078d7] underline-offset-4 hover:underline border-none p-0 h-auto",
        accent:
          "bg-[#0078d7] text-white hover:bg-[#1a88e1] active:bg-[#0062ae] border border-[#0078d7]",
      },
      size: {
        default: "h-9 px-4 py-1.5 text-xs",
        sm: "h-7.5 px-3 text-xs",
        lg: "h-10 px-5 text-sm font-semibold",
        icon: "h-9 w-9 p-0",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => {
    return (
      <button
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";

export { Button, buttonVariants };
