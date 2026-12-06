export interface ConceptVocabItem {
    concept_id: string;
    concept_name: string;
    visual_description: string;
    target_art: string;
}

export interface DisplayConcept {
    id: string;
    rawId: string;
    name: string;
    targetArt?: string;
    visualDescription?: string;
    confidence: number;
    isPositive: boolean;
}

export interface DetectedClassStats {
    className: string;
    displayName: string;
    type: "clothing" | "objects" | "mixed";
    frameCount: number;
    frameIndices: Set<number>;
    totalOccurrences: number;
    maxConfidence: number;
}

export const LABEL_NAME_MAP: Record<string, string> = {
    // Đạo cụ & Phụ kiện
    den_long: "Đèn lồng",
    fan: "Quạt giấy",
    non_quai_thau: "Nón quai thao",
    // Trang phục
    trangphuc_aobaba: "Áo bà ba",
    trangphuc_cungdinh_nam: "Trang phục nhạc công cung đình",
    trangphuc_cungdinh_nam_2: "Trang phục nhạc công cung đình",
    trangphuc_cungdinh_vucong: "Trang phục vũ công cung đình",
    trangphuc_cungdinh_vucong_2: "Trang phục vũ công cung đình",
    trangphuc_namhatxoan: "Trang phục nam hát xoan",
    trangphuc_namhatxoan2: "Trang phục nam hát xoan",
    trangphuc_nuhatxoan: "Trang phục nữ hát xoan",
    ttrangphuc_nuhatxoan: "Trang phục nữ hát xoan",
    trangphuc_quanho_nu: "Trang phục quan họ (Nữ)",
    trangphuc_quanho_nam: "Trang phục quan họ (Nam)",
    trangphuc_taynguyen: "Trang phục Tây Nguyên",
    ao_tu_than: "Áo tứ thân",
    ao_dai: "Áo dài",
    ao_ngu_than: "Áo ngũ thân",
    // Nhạc cụ
    cong_chieng: "Cồng chiêng",
    dan_bau: "Đàn bầu",
    dan_co: "Đàn cò (nhị)",
    dan_nhi: "Đàn nhị",
    dan_day: "Đàn đáy",
    dan_nguyet: "Đàn nguyệt",
    dan_sen: "Đàn sến",
    dan_tranh: "Đàn tranh",
    dan_ty_ba: "Đàn tỳ bà",
    ti_ba: "Đàn tỳ bà",
    guitar: "Đàn Guitar",
    trong: "Trống",
    trong_quan: "Trống quân",
    ken: "Kèn",
    sao: "Sáo",
    phach: "Phách",
    sinh_tien: "Sinh tiền",
};

export const AUDIO_LABEL_MAP: Record<string, string> = {
    CongChiengTayNguyen: "Cồng chiêng Tây Nguyên",
    NhaNhacCungDinhHue: "Nhã nhạc cung đình Huế",
    QuanHoBacNinh: "Quan họ Bắc Ninh",
    QuanHo: "Quan họ Bắc Ninh",
    DonCaTaiTu: "Đờn ca tài tử",
    HatXoanPhuTho: "Hát Xoan Phú Thọ",
    HatXoan: "Hát Xoan",
    CaTru: "Ca trù",
};

export const CONCEPT_VOCAB_MAP: Record<string, ConceptVocabItem> = {
    VC01: {
        concept_id: "VC01",
        concept_name: "Bối cảnh hoàng tộc Huế",
        visual_description:
            "Kiến trúc hoàng gia (cột son thếp vàng, ngói lưu ly, thềm điện Đại Nội, tường gạch đỏ/vàng cổ kính).",
        target_art: "Nhã nhạc cung đình Huế",
    },
    VC02: {
        concept_id: "VC02",
        concept_name: "Bên ngoài Đền thờ, Sân Đình",
        visual_description:
            "Sân đình làng lát gạch đỏ, bậc thềm gian điện đền miếu, cổng chùa làm hậu cảnh.",
        target_art: "Hát Xoan hoặc Quan Họ",
    },
    VC03: {
        concept_id: "VC03",
        concept_name: "Nhà gian",
        visual_description:
            "Không gian kiến trúc buôn làng với cột gỗ lớn, sàn gỗ mộc mạc hoặc mái tranh/lá cao vút đặc trưng.",
        target_art: "Cồng chiêng Tây Nguyên",
    },
    VC04: {
        concept_id: "VC04",
        concept_name: "Không gian âm nhạc nhỏ",
        visual_description:
            "Không gian trong nhà hẹp, nội thất gỗ mộc mạc (sập gụ, bàn trà), khoảng cách người diễn và khán giả rất gần.",
        target_art: "Ca trù",
    },
    VC05: {
        concept_id: "VC05",
        concept_name: "Sân khấu đờn ca tài tử",
        visual_description:
            "Nghệ sĩ đứng hát trên sân khấu nhỏ, ánh sáng hoặc phông nền biểu diễn có tổ chức.",
        target_art: "Đờn ca tài tử",
    },
    VC06: {
        concept_id: "VC06",
        concept_name: "Dàn nhạc công",
        visual_description:
            "Nhóm nhạc công từ 5 người trở lên, trang phục đồng bộ, ngồi hàng ngang thẳng tắp hướng mặt theo quy chuẩn.",
        target_art: "Nhã nhạc cung đình Huế",
    },
    VC07: {
        concept_id: "VC07",
        concept_name: "Lễ hội cồng chiêng",
        visual_description:
            "Nhóm người biểu diễn âm nhạc hoặc múa tập thể, sử dụng cồng hoặc chiêng quanh sân buôn làng hoặc đống lửa.",
        target_art: "Cồng chiêng Tây Nguyên",
    },
    VC08: {
        concept_id: "VC08",
        concept_name: "Cặp liền anh - liền chị",
        visual_description: "Nhiều cặp đôi nam - nữ đứng cạnh nhau, nam có thể cầm ô che cho nữ.",
        target_art: "Quan họ Bắc Ninh",
    },
    VC09: {
        concept_id: "VC09",
        concept_name: "Nhóm hát Ca Trù",
        visual_description:
            "Nhóm nhỏ 3 người ngồi trên thảm tre (nữ ở giữa, 2 người hỗ trợ hai bên), có đàn đáy và phách.",
        target_art: "Ca trù",
    },
    VC10: {
        concept_id: "VC10",
        concept_name: "Nhóm nghệ sĩ đờn ca tài tử",
        visual_description:
            "Nhóm nghệ sĩ đứng hoặc ngồi cạnh nhau trong không gian sân vườn, nhà chồi sông nước, chơi nhạc cụ.",
        target_art: "Đờn ca tài tử",
    },
    VC11: {
        concept_id: "VC11",
        concept_name: "Múa hát xoan",
        visual_description:
            "Nhóm người nữ mặc áo dài tối màu, đeo khăn màu đen đứng theo hàng ngũ biểu diễn.",
        target_art: "Hát Xoan",
    },
    VC12: {
        concept_id: "VC12",
        concept_name: "Dàn vũ công cung đình",
        visual_description:
            "Nhóm vũ công đứng trước múa theo đội hình, trang phục cung đình lộng lẫy, tay cầm quạt hoặc đèn lồng.",
        target_art: "Nhã nhạc cung đình Huế",
    },
    VC13: {
        concept_id: "VC13",
        concept_name: "Biểu diễn trên thuyền rồng",
        visual_description:
            "Nhóm nam - nữ đứng trên thuyền rồng biểu diễn giữa hồ hoặc dòng sông quan họ.",
        target_art: "Quan họ Bắc Ninh",
    },
    VC14: {
        concept_id: "VC14",
        concept_name: "Trong Đền thờ",
        visual_description:
            "Khung cảnh bên trong đền thờ, đình cổ đặc trưng bởi các trụ cột tròn lớn trang nghiêm.",
        target_art: "Hát Xoan",
    },
};

export function formatClassName(rawName: string): string {
    if (LABEL_NAME_MAP[rawName]) {
        return LABEL_NAME_MAP[rawName];
    }
    return rawName
        .split("_")
        .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
        .join(" ");
}
