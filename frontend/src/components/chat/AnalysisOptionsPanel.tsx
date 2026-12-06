"use client";

import type { Dispatch, SetStateAction } from "react";
import type { VideoAnalysisOptionsDto } from "@/lib/interface";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";

export type AnalysisOptions = VideoAnalysisOptionsDto & {
    raw_json: boolean;
};

interface AnalysisOptionsPanelProps {
    options: AnalysisOptions;
    setOptions: Dispatch<SetStateAction<AnalysisOptions>>;
}

export function AnalysisOptionsPanel({ options, setOptions }: AnalysisOptionsPanelProps) {
    return (
        <aside className="w-80 shrink-0 border-l border-border p-4 overflow-y-auto bg-card/40">
            <h3 className="font-semibold text-lg mb-4 text-foreground">Cài đặt Phân tích</h3>

            <div className="flex flex-col gap-4">
                <div>
                    <Label className="text-sm font-medium mb-1 block">
                        Frame Count: {options.frame_count}
                    </Label>
                    <Slider
                        value={[options.frame_count]}
                        onValueChange={(value) =>
                            setOptions((prev) => ({
                                ...prev,
                                frame_count: typeof value === "number" ? value : value[0],
                            }))
                        }
                        min={5}
                        max={50}
                        step={5}
                        className="w-full"
                    />
                </div>
                <div>
                    <Label className="text-sm font-medium mb-1 block">
                        Threshold: {options.threshold}
                    </Label>
                    <Slider
                        value={[options.threshold]}
                        onValueChange={(value) =>
                            setOptions((prev) => ({
                                ...prev,
                                threshold: typeof value === "number" ? value : value[0],
                            }))
                        }
                        min={0}
                        max={1}
                        step={0.1}
                        className="w-full"
                    />
                </div>
                <div className="flex items-center gap-2">
                    <Switch
                        id="raw-json"
                        checked={Boolean(options.raw_json)}
                        onCheckedChange={(checked) =>
                            setOptions((prev) => ({ ...prev, raw_json: checked }))
                        }
                    />
                    <Label htmlFor="raw-json">Hiển thị raw JSON</Label>
                </div>
            </div>
        </aside>
    );
}
