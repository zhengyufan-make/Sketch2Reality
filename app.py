"""Local GUI and smoke-test CLI for Sketch2Reality."""
import argparse
import os
from pathlib import Path
from PIL import Image
from s2r.workflow import ROOT, STYLES, DEFAULT_TEXT, generate, grade, read_report, select_raw, sheet
from s2r.rectify import detect_details as detect_page, warp as warp_page, outline as page_outline, fingerprint as image_fingerprint
from s2r.sketch_clean import sketch_steps, border_ink_fraction
from s2r.ranking import prepare, sample_strokes, structure_details, structure_visuals
from s2r.diagnostics import luminance_histogram
from s2r.presets import PALETTES, CUSTOM, color_card

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
EXAMPLES = ROOT / "examples"


def demo_run():
    with Image.open(EXAMPLES / "cottage.png") as sketch:
        out = generate(sketch, DEFAULT_TEXT)
    report = read_report(out)
    slot = report["recommended"]
    with Image.open(EXAMPLES / "blue-hour.png") as ref, Image.open(out / "sketch.png") as src:
        colored, color_dir = grade(out, slot, ref, .70)
        sheet([src, select_raw(out, slot), ref, colored],
              ["1  Input sketch", f"2  Recommended  #{slot}", "3  Reference palette", "4  Recolored  (70%)"],
              columns=4, size=240).save(out / "demo.jpg", quality=94)
    print("RUN", out.relative_to(ROOT).as_posix())
    for row in report["candidates"]:
        print("slot={slot} seed={seed} structure={structure:.4f} cosine={semantic_cosine:.4f} joint={joint:.4f}".format(**row))
    print("RECOMMENDED", slot)
    print("PALETTE", color_dir.relative_to(out).as_posix())
    print("TIMING_S", report["timing_s"])


def make_ui():
    import gradio as gr
    def auto_rectify(image):
        if image is None:
            return None, None, None, [], "请先上传照片。"
        points, method = detect_page(image)
        if points is None:
            return image, None, None, [], "未找到完整纸张边界。请在左图依次点击左上、右上、右下、左下四个角。"
        pts = points.tolist()
        corrected = warp_page(image, pts)
        hint = "自动识别完成" if method == "contour" else "纸边不完整，已根据可见边缘估计角点"
        return page_outline(image, pts), corrected, (image_fingerprint(image), corrected), [], hint + "：请检查绿框是否沿纸边、没有裁掉画作，再点「使用摆正结果」。识别有误可手动选四角。"

    def manual_point(image, points, evt: gr.SelectData):
        if image is None:
            raise gr.Error("请先上传照片。")
        if len(points) >= 4:
            points = []
        points = points + [list(evt.index)]
        if len(points) < 4:
            return page_outline(image, points), None, None, points, f"已选 {len(points)}/4 点；请依次选择左上、右上、右下、左下。"
        try:
            corrected = warp_page(image, points)
        except ValueError as exc:
            return page_outline(image, points), None, None, [], str(exc) + " 请重新点选。"
        return page_outline(image, points), corrected, (image_fingerprint(image), corrected), points, "手动摆正完成。请检查预览，再点「使用摆正结果」。"

    def clear_points(image):
        return image, None, None, [], "请在左图依次点击左上、右上、右下、左下四个角。"

    def apply_rectified(original, result):
        if original is None or result is None or image_fingerprint(original) != result[0]:
            raise gr.Error("请先自动识别或手动选择四角，检查预览后再使用。")
        return result[1], "已将摆正结果用于生成；原始照片文件未修改。"

    def preview_ink(image, sensitivity):
        try:
            steps = sketch_steps(image, sensitivity)
            result = steps["ink"]
        except ValueError as ex:
            raise gr.Error(str(ex)) from ex
        stages = [(steps["gray"],"1 灰度图"),(steps["background"],"2 背景亮度估计"),
                  (steps["normalized"],"3 光照归一化"),(result,"4 二值线稿")]
        message = "已提取线稿，请检查细线与纸边；确认后点击「使用线稿」。原照片未修改。"
        if border_ink_fraction(result) > .2:
            message += " 注意：图像边缘有较多黑色，可能是纸边，也可能是画作本身，系统不会自动删除。"
        return result, (image_fingerprint(image), result), message, stages

    def inspect_structure(run, slot):
        if not run:
            raise gr.Error("请先生成候选图。")
        with Image.open(Path(run)/"sketch.png") as im:
            _, ink = prepare(im.convert("RGB"))
        samples = sample_strokes(ink)
        candidate = select_raw(run, slot)
        metrics = structure_details(candidate, samples)
        edge, overlay = structure_visuals(candidate, samples)
        return edge, overlay, (
            f"候选 **#{slot}**：整体尺度 {metrics['coarse']:.3f}，局部尺度 {metrics['fine']:.3f}，"
            f"综合结构分 {metrics['total']:.3f}；局部背景干扰 {metrics['fine_clutter']:.3f}。"
            "红色表示草图笔画附近的候选边缘较远，绿色表示较近；不是语义分割或审美评分。"
        )

    def inspect_histogram(run, slot, result):
        if not run or result is None:
            raise gr.Error("请先生成图片并应用配色。")
        original = select_raw(run,slot)
        return luminance_histogram(original, result), f"候选 #{slot} 的原图与当前配色图亮度分布（纵轴独立归一化）。"

    def apply_ink(original, result):
        if original is None or result is None or image_fingerprint(original) != result[0]:
            raise gr.Error("图片已更改或尚无线稿，请重新提取并检查。")
        return result[1], "已将线稿用于生成；原始照片文件未修改。"

    def choose_palette(name):
        if name == CUSTOM:
            return gr.update(value=None), "请在下方上传自己的参考图或色卡。", None
        return color_card(name), "已选择预设色卡；点击「应用配色」查看效果。", None

    def generate_click(mode, upload, canvas, text, style, seed, gamma):
        try:
            out = generate(canvas if mode == "在线手绘" else upload, text, style, seed, gamma)
        except ValueError as ex:
            raise gr.Error(str(ex)) from ex
        data = read_report(out)
        top = data["recommended"]
        gallery = [(select_raw(out, c["slot"]), f"#{c['slot']} · seed {c['seed']}"
                    + (" · 推荐" if c["slot"] == top else "")) for c in data["candidates"]]
        rows = ["| 候选 | 轮廓贴合 | 文图余弦 | 组内综合 |", "|---|---:|---:|---:|"]
        for c in data["candidates"]:
            rows.append(f"| {'★ ' if c['slot']==top else ''}#{c['slot']} | {c['structure']:.3f} | {c['semantic_cosine']:.3f} | {c['joint']:.3f} |")
        return str(out), gallery, "\n".join(rows), str(top), select_raw(out, top), None, f"推荐 **#{top}**。四张原图和分数已保存在 `outputs/runs/{out.name}/`。"

    def choose(run, slot):
        if not run:
            return None, None, "请先生成候选。"
        return select_raw(run, slot), None, f"当前选中 **#{slot}**。应用配色只处理这张原图。"

    def color_click(run, slot, ref, strength, brightness):
        try:
            colored, dest = grade(run, slot, ref, strength, brightness)
        except ValueError as ex:
            raise gr.Error(str(ex)) from ex
        return colored, f"已另存至 `{dest.relative_to(ROOT).as_posix()}/colored.png`；原图与推荐分未改变。"

    css = """
    .gradio-container {max-width: 1320px !important; margin: auto; background: #f5f7fc !important; color: #202d42; font-family: 'Microsoft YaHei', sans-serif;}
    .gradio-container .main {background: transparent !important;}
    .hero {padding: 22px 0 18px; border-bottom: 1px solid #dfe6f1;}
    .gradio-container .hero h1 {font-size: 29px; line-height: 1.25; margin: 0; color: #1d2d47 !important;}
    .gradio-container .hero h1 span {font-size: .52em; font-weight: 400; color: #8190a5 !important; margin-left: 8px;}
    .section-title {margin: 20px 0 4px;}
    .section-title h2 {font-size: 20px; line-height: 1.4; margin: 0; color: #1d2d47;}
    .panel {background: white; border: 1px solid #e2e8f2; border-radius: 17px; padding: 18px !important; box-shadow: 0 5px 18px #354c7010;}
    button.primary {background: #315f9f !important; border-color: #315f9f !important; color: white !important; font-weight: 700 !important;}
    .gradio-container button {border-radius: 10px !important;}
    .gradio-container footer {opacity: .65;}
    @media (max-width: 700px) {.hero {padding: 18px 0;} .hero h1 {font-size: 25px;} .panel {padding: 12px !important;}}
    """
    with gr.Blocks(title="妙笔成真 · Sketch2Reality", css=css) as ui:
        gr.HTML('<div class="hero"><h1>妙笔成真 <span>Sketch2Reality</span></h1></div>')
        state = gr.State(None)
        gr.HTML('<div class="section-title"><h2>草图生成</h2></div>')
        with gr.Row():
            with gr.Column(elem_classes="panel"):
                mode = gr.Radio(["示例 / 上传", "在线手绘"], value="示例 / 上传", label="草图来源")
                upload = gr.Image(value=str(EXAMPLES/"cottage.png"), source="upload", type="pil", image_mode="RGBA",
                                  interactive=True, height=300, label="草图 · 默认小屋可直接试跑")
                with gr.Accordion("纸张摆正", open=False) as paper_panel:
                    gr.Markdown("上传后尝试识别纸张四角。请检查绿框，准确后点击「使用摆正结果」；识别失败或不准时可在左图按顺序点击四角。")
                    with gr.Row():
                        marked = gr.Image(type="pil", interactive=False, label="纸边预览 · 点击左上→右上→右下→左下", height=220)
                        rectified = gr.Image(type="pil", interactive=False, label="摆正预览", height=220)
                    points_state = gr.State([])
                    rect_state = gr.State(None)
                    with gr.Row():
                        auto_button = gr.Button("重新识别", size="sm")
                        reset_button = gr.Button("重新选四角", size="sm")
                        apply_button = gr.Button("使用摆正结果", size="sm")
                    rect_status = gr.Markdown("上传纸质照片后会自动检测；电子线稿可以直接生成。")
                with gr.Accordion("线稿提取", open=False) as ink_panel:
                    gr.Markdown("可在摆正并应用后提取线稿；先检查预览，再决定是否用于生成。更高灵敏度会保留更多淡线，也可能引入噪声。")
                    ink_strength = gr.Slider(0,1,value=.55,step=.05,label="线稿灵敏度")
                    with gr.Row():
                        ink_button = gr.Button("提取线稿", size="sm")
                        apply_ink_button = gr.Button("使用线稿", size="sm")
                    ink_image = gr.Image(type="pil", interactive=False, label="线稿预览", height=240)
                    ink_steps = gr.Gallery(label="预处理过程：灰度、背景估计、光照归一化、线稿", columns=4, rows=1, height=200)
                    ink_state = gr.State(None)
                    ink_status = gr.Markdown("尚未提取。")
                canvas = gr.Image(source="canvas", tool="color-sketch", type="pil", image_mode="RGBA", invert_colors=False,
                                  shape=(512,512), height=310, brush_color="#111111", brush_radius=4,
                                  visible=False, interactive=True, label="白底手绘板")
                with gr.Row(visible=False) as drawing_tools:
                    pencil = gr.Button("画笔", size="sm")
                    eraser = gr.Button("橡皮擦", size="sm")
            with gr.Column(elem_classes="panel"):
                text = gr.Textbox(value=DEFAULT_TEXT, label="画的是什么？（推荐英文）", lines=2)
                style = gr.Dropdown(list(STYLES), value="写实摄影", label="风格")
                with gr.Accordion("高级设置 · 随机种子与结构强度", open=False):
                    seed = gr.Number(value=42, precision=0, label="起始种子 · 连续取四个")
                    gamma = gr.Slider(0,1,value=.45,step=.05,label="结构引导强度")
                run_button = gr.Button("生成四张并推荐", variant="primary")
        gr.HTML('<div class="section-title"><h2>生成结果</h2></div>')
        with gr.Row():
            gallery = gr.Gallery(label="按生成顺序保留全部原图", columns=2, rows=2, height=400, object_fit="contain")
            score_md = gr.Markdown("得分仅供组内比较。")
        slot = gr.Radio(["1","2","3","4"], value="1", label="选择图片")
        with gr.Accordion("结构评分过程（课程算法）", open=False):
            gr.Markdown("先选择候选编号，再点击分析。绿线是草图笔画与生成图边缘接近的地方，红线表示距离较远。")
            inspect_button = gr.Button("分析选中候选的结构")
            with gr.Row():
                edge_image = gr.Image(label="生成图细尺度边缘", interactive=False, height=240)
                match_image = gr.Image(label="草图笔画匹配可视化", interactive=False, height=240)
            metrics_text = gr.Markdown()
        gr.HTML('<div class="section-title"><h2>色彩调整</h2></div>')
        palette_choice = gr.Dropdown(list(PALETTES)+[CUSTOM], value="月夜冷蓝", label="选择预设色卡或自定义参考图")
        palette_status = gr.Markdown()
        with gr.Row():
            original = gr.Image(label="选中原图", type="pil", interactive=False, height=220)
            ref = gr.Image(value=color_card("月夜冷蓝"), type="pil", label="参考照片或色卡", interactive=True, height=220)
            colored = gr.Image(label="配色后", type="pil", interactive=False, height=220)
        strength = gr.Slider(0,1,value=.70,step=.05,label="配色强度 · 0 不改变色调")
        brightness = gr.Slider(-1,1,value=.35,step=.05,label="画面亮度 · 0 保留原亮度，正值提亮")
        color_button = gr.Button("应用配色")
        status = gr.Markdown()
        with gr.Accordion("颜色处理分析 · 亮度直方图（课程算法）", open=False):
            hist_button = gr.Button("查看亮度直方图")
            hist_image = gr.Image(label="原图与配色后亮度分布", interactive=False, height=240)
            hist_info = gr.Markdown()
        mode.input(lambda m: (gr.update(visible=m!="在线手绘"), gr.update(visible=m=="在线手绘"),
                              gr.update(visible=m=="在线手绘"), gr.update(visible=m!="在线手绘"),
                              gr.update(visible=m!="在线手绘")),
                   mode, [upload,canvas,drawing_tools,paper_panel,ink_panel])
        scan_outputs = [marked, rectified, rect_state, points_state, rect_status]
        upload.upload(auto_rectify, upload, scan_outputs, api_name="auto_rectify")
        auto_button.click(auto_rectify, upload, scan_outputs, api_name="retry_rectify")
        marked.select(manual_point, [upload,points_state], scan_outputs, api_name="paper_point")
        reset_button.click(clear_points, upload, scan_outputs, api_name="reset_paper")
        apply_button.click(apply_rectified, [upload,rect_state], [upload,rect_status], api_name="apply_rectify")
        ink_button.click(preview_ink, [upload,ink_strength], [ink_image,ink_state,ink_status,ink_steps], api_name="preview_ink")
        apply_ink_button.click(apply_ink, [upload,ink_state], [upload,ink_status], api_name="apply_ink")
        palette_choice.input(choose_palette, palette_choice, [ref,palette_status,colored], api_name="choose_palette")
        ref.upload(lambda: (gr.update(value=CUSTOM), "已上传自定义参考图；点击「应用配色」查看效果。", None),
                   None, [palette_choice,palette_status,colored], api_name="custom_palette_uploaded")
        pencil.click(lambda: gr.update(brush_color="#111111", brush_radius=4), None, canvas, api_name="pencil")
        eraser.click(lambda: gr.update(brush_color="#ffffff", brush_radius=20), None, canvas, api_name="eraser")
        run_button.click(generate_click, [mode,upload,canvas,text,style,seed,gamma],
                         [state,gallery,score_md,slot,original,colored,status], api_name="four")
        slot.input(choose, [state,slot], [original,colored,status], api_name="choose")
        color_button.click(color_click, [state,slot,ref,strength,brightness], [colored,status], api_name="palette")
        inspect_button.click(inspect_structure,[state,slot],[edge_image,match_image,metrics_text],api_name="inspect_structure")
        hist_button.click(inspect_histogram,[state,slot,colored],[hist_image,hist_info],api_name="inspect_histogram")
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Generate a four-candidate, scored, recolored cottage example.")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if args.demo:
        demo_run()
    else:
        make_ui().launch(server_name="127.0.0.1", server_port=args.port, share=False, show_error=True)
