import os
import base64
import tempfile
from io import BytesIO

import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

# Load API key from .env
load_dotenv()

API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not API_KEY:
    st.error("ROBOFLOW_API_KEY not found in .env file")
    st.stop()

# Streamlit page configuration
st.set_page_config(
    page_title="Image Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Image Detection using Roboflow")

# Initialize Roboflow client
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
)

# Upload image
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    # Save image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        image.save(temp_file.name)
        temp_path = temp_file.name

    try:
        with st.spinner("Detecting objects..."):

            result = client.run_workflow(
                workspace_name="baranis-workspace-t33tj",
                workflow_id="detect-count-and-visualize-6",
                images={"image": temp_path},
                use_cache=False
            )

        workflow_output = result[0]

        with col2:
            st.subheader("Detection Result")

            # Count final predictions only
            predictions = workflow_output.get("predictions", [])

            st.metric(
                "Objects Detected",
                len(predictions)
            )

            # Display annotated image
            output_image = workflow_output.get("output_image")

            if output_image:

                # Remove Base64 prefix if present
                if "," in output_image:
                    output_image = output_image.split(",", 1)[1]

                image_bytes = base64.b64decode(output_image)

                detected_image = Image.open(
                    BytesIO(image_bytes)
                )

                st.image(
                    detected_image,
                    use_container_width=True
                )

            else:
                st.warning("No annotated image returned.")

        # Debug section
        with st.expander("Debug Output"):
            st.write("Predictions:", predictions)
            st.json(workflow_output)

    except Exception as e:
        st.error(f"Error: {e}")

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)