import gradio as gr
import pandas as pd

from predictor import predict_image


# ============================================================
# Prediction Function
# ============================================================

def classify(image, model_name):

    if image is None:
        return (
            "Please upload an image.",
            "",
            pd.DataFrame(),
            "",
            "",
            ""
        )

    result = predict_image(image, model_name)

    top3 = pd.DataFrame(result["top3"])

    return (
        result["prediction"],
        f"{result['confidence']:.2f} %",
        top3,
        result["accuracy"],
        result["parameters"],
        result["inference"]
    )


# ============================================================
# Main Interface
# ============================================================

with gr.Blocks(
    title="Satellite Land-Use Classification Dashboard"
) as demo:

    gr.Markdown("""
# 🛰 Satellite Land-Use Classification Dashboard

### Comparative Analysis of Deep Learning Models using the EuroSAT RGB Dataset

This dashboard classifies satellite land-use images using **Custom CNN**, **MobileNetV2**, and **EfficientNetB0**.

Upload a satellite image, choose a model, and compare the classification results.
""")

    with gr.Tabs():

        # ============================================================
        # Prediction Tab
        # ============================================================

        with gr.Tab("🛰 Prediction"):

            with gr.Row():

                # ---------------- Left Column ---------------- #

                with gr.Column(scale=1):

                    image = gr.Image(
                        type="pil",
                        label="Upload Satellite Image",
                        height=240
                    )

                    gr.Examples(
                        examples=[
                            ["sample_images/AnnualCrop.jpg"],
                            ["sample_images/Forest.jpg"],
                            ["sample_images/HerbaceousVegetation.jpg"],
                            ["sample_images/Highway.jpg"],
                            ["sample_images/Industrial.jpg"],
                            ["sample_images/Pasture.jpg"],
                            ["sample_images/PermanentCrop.jpg"],
                            ["sample_images/Residential.jpg"],
                            ["sample_images/River.jpg"],
                            ["sample_images/SeaLake.jpg"]
                        ],
                        inputs=image,
                        label="Try These Example Images"
                    )

                    model = gr.Radio(
                        choices=[
                            "Custom CNN",
                            "MobileNetV2",
                            "EfficientNetB0"
                        ],
                        value="EfficientNetB0",
                        label="Select Model"
                    )

                    predict = gr.Button(
                        "🚀 Predict",
                        variant="primary"
                    )

                # ---------------- Right Column ---------------- #

                with gr.Column(scale=1):

                    prediction = gr.Textbox(
                        label="🏷️ Predicted Class"
                    )

                    confidence = gr.Textbox(
                        label="🎯 Confidence"
                    )

                    top3 = gr.Dataframe(
                        headers=["Class", "Confidence (%)"],
                        label="🏆 Top 3 Predictions"
                    )

                    accuracy = gr.Textbox(
                        label="📈 Test Accuracy"
                    )

                    parameters = gr.Textbox(
                        label="⚙️ Parameters"
                    )

                    inference = gr.Textbox(
                        label="⏱️ Inference Time"
                    )

            predict.click(
                fn=classify,
                inputs=[
                    image,
                    model
                ],
                outputs=[
                    prediction,
                    confidence,
                    top3,
                    accuracy,
                    parameters,
                    inference
                ]
            )

        # ============================================================
        # Model Comparison Tab
        # ============================================================

        with gr.Tab("📊 Model Comparison"):

            gr.Markdown("# 📊 Deep Learning Model Comparison")

            gr.Markdown("""
        This project evaluates three deep learning architectures for satellite land-use classification using the EuroSAT RGB dataset.
        """)

            comparison_df = pd.DataFrame({
                "Model": [
                    "Custom CNN",
                    "MobileNetV2",
                    "EfficientNetB0"
                ],
                "Test Accuracy": [
                    "89.70%",
                    "86.12%",
                    "92.05%"
                ],
                "Parameters": [
                    "2,194,122",
                    "2,588,490",
                    "4,380,077"
                ],
                "Inference Time": [
                    "78.62 ms/image",
                    "82.06 ms/image",
                    "85.87 ms/image"
                ]
            })

            gr.Dataframe(
                value=comparison_df,
                interactive=False
            )

            gr.Markdown("""
        ### 📌 Key Findings

        - ✅ **EfficientNetB0** achieved the **highest classification accuracy (92.05%)**.
        - ⚡ **Custom CNN** achieved the **fastest inference time**.
        - 📱 **MobileNetV2** provides a lightweight transfer-learning solution suitable for resource-constrained environments.
        - ⚖️ The comparison demonstrates the trade-off between prediction accuracy and computational complexity.
        """)

        # ============================================================
        # Dataset Tab
        # ============================================================

        with gr.Tab("🌍 Dataset"):

            gr.Markdown("# 🌍 EuroSAT RGB Dataset")

            dataset_df = pd.DataFrame({
                "Property":[
                    "Dataset",
                    "Source",
                    "Total Images",
                    "Classes",
                    "Image Size",
                    "Image Type",
                    "Task"
                ],
                "Value":[
                    "EuroSAT RGB",
                    "Sentinel-2",
                    "27,000",
                    "10",
                    "64 × 64",
                    "RGB",
                    "Satellite Land-Use Classification"
                ]
            })

            gr.Dataframe(
                value=dataset_df,
                interactive=False
            )

            gr.Markdown("## 📂 Land-Use Classes")

            classes_df = pd.DataFrame({
                "Class":[
                    "AnnualCrop",
                    "Forest",
                    "HerbaceousVegetation",
                    "Highway",
                    "Industrial",
                    "Pasture",
                    "PermanentCrop",
                    "Residential",
                    "River",
                    "SeaLake"
                ]
            })

            gr.Dataframe(
                value=classes_df,
                interactive=False
            )

            gr.Markdown("""
        ### Dataset Summary

        The EuroSAT RGB dataset contains Sentinel-2 satellite images covering ten different land-use categories. It is widely used as a benchmark dataset for evaluating image classification models in remote sensing.
        """)

        # ============================================================
        # About Tab
        # ============================================================

        with gr.Tab("ℹ️ About"):

            gr.Markdown("# ℹ️ About This Project")

            about_df = pd.DataFrame({
                "Information":[
                    "Project",
                    "Author",
                    "Programme",
                    "University",
                    "Course",
                    "Framework",
                    "Programming Language",
                    "Dataset"
                ],
                "Details":[
                    "Satellite Land-Use Classification",
                    "Akhil Nair",
                    "MSc Software Engineering",
                    "University of Europe for Applied Sciences",
                    "Pattern Recognition",
                    "TensorFlow / Keras + Gradio",
                    "Python",
                    "EuroSAT RGB"
                ]
            })

            gr.Dataframe(
                value=about_df,
                interactive=False
            )

        #     gr.Markdown("""
        # # 🔗 Project Links

        # These links point to the final project resources.

        # - 📄 **Overleaf Report:**
        # https://www.overleaf.com/7943869172cbkvcpcmkgfs#68dbe8

        # - 💻 **GitHub Repository:**
        # https://github.com/ascknair/Satellite-LandUse-Classifier-App

        # - 📊 **Kaggle Notebook:**
        # https://www.kaggle.com/code/ascknair/satellite-land-use-classification

        # - 🤗 **Hugging Face Space:**
        # https://huggingface.co/spaces/ascknair/satellite-land-use-classifier

        # ---

        **© 2026 Akhil Nair**

        Pattern Recognition Project

        University of Europe for Applied Sciences
        """)

if __name__ == "__main__":
    demo.launch(
    theme=gr.themes.Soft()
)