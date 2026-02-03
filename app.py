import streamlit as st
import face_recognition
import cv2
import numpy as np
import json
import os
from PIL import Image, ImageOps
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
from datetime import datetime
import base64
from io import BytesIO
import multiprocessing
import itertools

# Configuration
DATA_DIR = "missing_persons_data"
IMAGES_DIR = os.path.join(DATA_DIR, "images")
DETAILS_FILE = os.path.join(DATA_DIR, "details.json")
ENCODINGS_FILE = os.path.join(DATA_DIR, "encodings.json")

# Email configuration
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Initialize data files
if not os.path.exists(DETAILS_FILE):
    with open(DETAILS_FILE, 'w') as f:
        json.dump({}, f)

if not os.path.exists(ENCODINGS_FILE):
    with open(ENCODINGS_FILE, 'w') as f:
        json.dump({}, f)

class MissingPersonSystem:
    def __init__(self):
        self.load_data()
        # Face detection model - 'hog' is faster, 'cnn' is more accurate
        self.face_detection_model = "hog"  # Change to "cnn" for better accuracy but slower processing
    
    def load_data(self):
        """Load existing data from JSON files"""
        try:
            with open(DETAILS_FILE, 'r') as f:
                self.details = json.load(f)
        except:
            self.details = {}
        
        try:
            with open(ENCODINGS_FILE, 'r') as f:
                encodings_data = json.load(f)
                self.encodings = {}
                for name, encoding_list in encodings_data.items():
                    self.encodings[name] = np.array(encoding_list)
        except:
            self.encodings = {}
    
    def save_data(self):
        """Save data to JSON files"""
        with open(DETAILS_FILE, 'w') as f:
            json.dump(self.details, f, indent=2)
        
        # Convert numpy arrays to lists for JSON serialization
        encodings_data = {}
        for name, encoding in self.encodings.items():
            encodings_data[name] = encoding.tolist()
        
        with open(ENCODINGS_FILE, 'w') as f:
            json.dump(encodings_data, f, indent=2)
    
    def validate_image(self, image_input):
        """Validate and convert image to proper format for face_recognition - ENHANCED VERSION"""
        try:
            # Handle different input types
            if isinstance(image_input, np.ndarray):
                # Already a numpy array
                if len(image_input.shape) == 3:
                    image = Image.fromarray(image_input)
                else:
                    st.error("Invalid numpy array format")
                    return None
            elif hasattr(image_input, 'getvalue'):
                # Streamlit UploadedFile object
                try:
                    file_bytes = image_input.getvalue()
                    image = Image.open(BytesIO(file_bytes))
                except Exception as e:
                    st.error(f"Error reading Streamlit file: {str(e)}")
                    return None
            elif hasattr(image_input, 'read'):
                # Other file-like objects
                try:
                    image = Image.open(image_input)
                except Exception as e:
                    st.error(f"Failed to open image file: {str(e)}")
                    return None
            elif isinstance(image_input, Image.Image):
                # Already a PIL Image
                image = image_input
            else:
                st.error(f"Unsupported image input type: {type(image_input)}")
                return None
            
            # Fix orientation based on EXIF data
            try:
                image = ImageOps.exif_transpose(image)
            except Exception:
                pass  # Skip if EXIF processing fails
            
            # Convert to RGB - This is the most critical step
            if image.mode == 'RGBA':
                # Create white background and paste RGBA image
                background = Image.new('RGB', image.size, (255, 255, 255))
                background.paste(image, mask=image.split()[-1] if len(image.split()) == 4 else None)
                image = background
            elif image.mode == 'P':
                # Convert palette mode to RGB
                image = image.convert('RGB')
            elif image.mode == 'L':
                # Convert grayscale to RGB
                image = image.convert('RGB')
            elif image.mode != 'RGB':
                # Convert any other mode to RGB
                image = image.convert('RGB')
            
            # Scale down image if it's too large
            max_size = 1600
            if max(image.size) > max_size:
                image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Ensure minimum size for good face detection
            min_size = 200
            if min(image.size) < min_size:
                # Calculate new size maintaining aspect ratio
                ratio = min_size / min(image.size)
                new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert PIL Image to numpy array (RGB format for face_recognition)
            img_array = np.array(image)
            
            # Critical validation and conversion steps
            if len(img_array.shape) != 3:
                st.error("Image must have 3 dimensions")
                return None
            
            if img_array.shape[2] != 3:
                st.error("Image must have 3 color channels (RGB)")
                return None
            
            # Ensure 8-bit format (0-255 range) - This is absolutely critical!
            if img_array.dtype == np.float64 or img_array.dtype == np.float32:
                # Convert from float to uint8
                if img_array.max() <= 1.0:
                    # Normalize from 0-1 to 0-255
                    img_array = (img_array * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)
            elif img_array.dtype != np.uint8:
                # Force conversion to uint8
                img_array = img_array.astype(np.uint8)
            
            # Final validation - ensure values are in correct range
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            
            # Final check
            if img_array.dtype != np.uint8:
                st.error("Failed to convert image to uint8 format")
                return None
            
            return img_array
            
        except Exception as e:
            st.error(f"Image validation failed: {str(e)}")
            return None
    
    def detect_faces_in_image(self, image_array):
        """Detect faces in image using the specified model"""
        try:
            # Validate input array format
            if not isinstance(image_array, np.ndarray):
                return [], "Input must be a numpy array"
            
            if image_array.dtype != np.uint8:
                return [], f"Image array must be uint8, got {image_array.dtype}"
            
            if len(image_array.shape) != 3 or image_array.shape[2] != 3:
                return [], f"Image must be RGB format with 3 channels, got shape {image_array.shape}"
            
            # Ensure the array is contiguous in memory (sometimes required by face_recognition)
            if not image_array.flags['C_CONTIGUOUS']:
                image_array = np.ascontiguousarray(image_array)
            
            # Use face_recognition API
            face_locations = face_recognition.face_locations(
                image_array, 
                number_of_times_to_upsample=1,
                model=self.face_detection_model
            )
            return face_locations, None
            
        except Exception as e:
            return [], f"Face detection failed: {str(e)}"
    
    def encode_face(self, image_array):
        """Encode face from image array"""
        try:
            # Find face locations using the improved detection method
            face_locations, error_msg = self.detect_faces_in_image(image_array)
            
            if error_msg:
                return None, error_msg
            
            if len(face_locations) == 0:
                return None, "No face detected in the image. Please ensure the image contains a clear, front-facing face."
            
            if len(face_locations) > 1:
                return None, f"Multiple faces detected ({len(face_locations)} faces). Please upload an image with only one face."
            
            # Generate face encoding using the detected face location
            face_encodings = face_recognition.face_encodings(
                image_array, 
                face_locations,
                num_jitters=1
            )
            
            if len(face_encodings) == 0:
                return None, "Could not generate face encoding from the detected face."
            
            return face_encodings[0], "Success"
        
        except Exception as e:
            return None, f"Face encoding failed: {str(e)}"
    
    def save_image_to_directory(self, image_array, name):
        """Save image directly to directory"""
        try:
            # Convert array back to PIL Image
            pil_image = Image.fromarray(image_array)
            
            # Generate filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            safe_name = name.replace(' ', '_').replace('/', '_').replace('\\', '_')
            image_filename = f"{safe_name}_{timestamp}.jpg"
            image_path = os.path.join(IMAGES_DIR, image_filename)
            
            # Save image
            pil_image.save(image_path, 'JPEG', quality=95)
            
            return image_path, "Image saved successfully"
            
        except Exception as e:
            return None, f"Failed to save image: {str(e)}"
    
    def add_missing_person(self, name, missing_date, email, image_input, lat=None, lon=None, city=None):
        """Add a new missing person to the database"""
        try:
            # Validate and process image
            img_array = self.validate_image(image_input)
            if img_array is None:
                return False, "Invalid image format or processing failed"
            
            # Save image to directory first
            image_path, save_message = self.save_image_to_directory(img_array, name)
            if image_path is None:
                return False, save_message
            
            # Encode face
            encoding, message = self.encode_face(img_array)
            if encoding is None:
                # Clean up saved image if encoding fails
                try:
                    os.remove(image_path)
                except:
                    pass
                return False, message
            
            # Store details and encoding
            self.details[name] = {
                'email': email,
                'missing_date': missing_date,
                'image_path': image_path,
                'added_date': datetime.now().isoformat(),
                'latitude': lat,
                'longitude': lon,
                'city': city
            }
            
            self.encodings[name] = encoding
            
            # Save to files
            self.save_data()
            
            return True, "Missing person added successfully"
        
        except Exception as e:
            return False, f"Error adding missing person: {str(e)}"
    
    def find_person(self, image_input):
        """Find matching person from live image"""
        try:
            # First validate and process the image
            image_array = self.validate_image(image_input)
            if image_array is None:
                return None, "Failed to process input image"
            
            # Find faces in the image using improved detection
            face_locations, error_msg = self.detect_faces_in_image(image_array)
            
            if error_msg:
                return None, error_msg
            
            if len(face_locations) == 0:
                return None, "No face detected in the image. Please ensure good lighting and a clear view of the face."
            
            # Get face encodings for all detected faces
            face_encodings = face_recognition.face_encodings(
                image_array, 
                face_locations,
                num_jitters=1
            )
            
            if len(face_encodings) == 0:
                return None, "Could not generate face encodings from detected faces."
            
            matches = []
            
            # Compare each detected face with stored encodings
            for i, face_encoding in enumerate(face_encodings):
                # Compare with all stored encodings
                for name, stored_encoding in self.encodings.items():
                    # Use face_recognition's built-in comparison
                    match_results = face_recognition.compare_faces(
                        [stored_encoding], 
                        face_encoding, 
                        tolerance=0.6
                    )
                    
                    if match_results[0]:  # If match found
                        # Calculate distance for confidence scoring
                        distance = face_recognition.face_distance([stored_encoding], face_encoding)[0]
                        
                        matches.append({
                            'name': name,
                            'distance': distance,
                            'confidence': (1 - distance) * 100,
                            'face_location': face_locations[i],
                            'details': self.details[name]
                        })
            
            if matches:
                # Return the best match (lowest distance/highest confidence)
                best_match = min(matches, key=lambda x: x['distance'])
                return best_match, f"Match found with {best_match['confidence']:.1f}% confidence"
            else:
                face_count = len(face_locations)
                return None, f"No match found among {face_count} detected face(s). The person may not be in our database."
        
        except Exception as e:
            return None, f"Error during recognition: {str(e)}"
    
    def get_location_from_ip(self):
        """Get approximate location from IP address"""
        try:
            response = requests.get('http://ipinfo.io/json', timeout=5)
            data = response.json()
            
            if 'loc' in data:
                lat, lon = data['loc'].split(',')
                return float(lat), float(lon), data.get('city', 'Unknown')
            else:
                # Default location if unable to get IP location
                return 28.7041, 77.1025, "Delhi"  # Default to Delhi, India
        except:
            return 28.7041, 77.1025, "Delhi"  # Default location
    
    def send_email_alert(self, email, person_name, location_info):
        """Send email alert when person is found"""
        try:
            # Securely fetch from secrets.toml
            sender_email = "syedak1234lf@gmail.com"
            sender_password = "fpgr firn dmpg auwb"

            lat, lon, city = location_info
            maps_link = f"https://www.google.com/maps?q={lat},{lon}"

            # Compose message
            msg = MIMEMultipart()
            msg['From'] = sender_email
            msg['To'] = email
            msg['Subject'] = f"ALERT: {person_name} has been found!"

            body = f"""
    URGENT ALERT: Missing Person Found

    Good news! {person_name} has been spotted and recognized by our system.

    Location Details:
    - City: {city}
    - Coordinates: {lat}, {lon}
    - Google Maps Link: {maps_link}
    - Time Found: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

    Please verify this information and take appropriate action.

    This is an automated message from the Missing Person Recognition System.
    """
            msg.attach(MIMEText(body, 'plain'))

            # Send email
            server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
            server.quit()

            return True, "✅ Email sent successfully"

        except Exception as e:
            return False, f"❌ Email sending failed: {str(e)}"

# Initialize system
@st.cache_resource
def get_system():
    return MissingPersonSystem()

def main():
    st.set_page_config(
        page_title="Missing Person Recognition System",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 Missing Person Recognition System")
    st.markdown("---")
    
    system = get_system()
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📝 Report Missing Person", "🔍 Find Missing Person", "⚙️ Settings"])
    
    with tab1:
        st.header("Report a Missing Person")
        
        with st.form("missing_person_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                name = st.text_input("Full Name*", placeholder="Enter the full name")
                missing_date = st.date_input("Date When Person Went Missing*")
                email = st.text_input("Contact Email*", placeholder="your.email@example.com")
            
            with col2:
                uploaded_file = st.file_uploader(
                    "Upload a Clear, Front-Facing Photo*",
                    type=['jpg', 'jpeg', 'png'],
                    help="Please upload a clear photo showing the person's face"
                )
                
                if uploaded_file is not None:
                    # Display uploaded image
                    try:
                        # Process and display image safely
                        processed_array = system.validate_image(uploaded_file)
                        if processed_array is not None:
                            display_image = Image.fromarray(processed_array)
                            st.image(display_image, caption="Uploaded Image", width=200)
                        else:
                            st.error("Cannot process uploaded image")
                    except Exception as e:
                        st.error(f"Cannot display image: {str(e)}")
            
            submitted = st.form_submit_button("Submit Report", type="primary")
            
            if submitted:
                # Validation
                if not all([name, missing_date, email, uploaded_file]):
                    st.error("Please fill in all required fields and upload an image.")
                elif "@" not in email:
                    st.error("Please enter a valid email address.")
                else:
                    with st.spinner("Processing..."):
                        lat, lon, city = system.get_location_from_ip()
                        success, message = system.add_missing_person(
                            name, missing_date.isoformat(), email, uploaded_file, lat, lon, city
                        )
                        
                        if success:
                            st.success(f"✅ {message}")
                        else:
                            st.error(f"❌ {message}")
    
    with tab2:
        st.header("Find Missing Person")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Live Camera Feed")
            
            # Camera input
            camera_image = st.camera_input("Take a picture to search for missing persons")
            
            if camera_image is not None:
                with st.spinner("Scanning for faces..."):
                    try:
                        # Find person using the camera image directly
                        match, message = system.find_person(camera_image)
                        
                        if match is not None:
                            st.success(f"🎉 **PERSON FOUND!**")
                            
                            # Display match information
                            col_info1, col_info2 = st.columns(2)
                            
                            with col_info1:
                                st.write(f"**Name:** {match['name']}")
                                st.write(f"**Missing Since:** {match['details']['missing_date']}")
                                st.write(f"**Match Confidence:** {match['confidence']:.1f}%")
                                st.write(f"**Detection Model:** {system.face_detection_model.upper()}")
                                
                                # Load and display stored image
                                try:
                                    stored_image = Image.open(match['details']['image_path'])
                                    st.image(stored_image, caption="Stored Photo", width=200)
                                except Exception:
                                    st.write("Stored image not available")
                            
                            with col_info2:
                                # Get location
                                lat, lon, city = system.get_location_from_ip()
                                location_info = (lat, lon, city)

                                st.write(f"**Current Location:** {city}")
                                st.write(f"**Coordinates:** {lat}, {lon}")
                                stored_lat = match['details'].get('latitude', 0.0)
                                stored_lon = match['details'].get('longitude', 0.0)
                                stored_city = match['details'].get('city', 'Unknown')
                                # Display map
                                st.write(f"**📍 Reported Missing Location:** {stored_city} ({stored_lat}, {stored_lon})")
                                st.map([{"lat": stored_lat, "lon": stored_lon}])
                                
                                # Google Maps link
                                maps_link = f"https://www.google.com/maps?q={stored_lat},{stored_lon}"
                                st.markdown(f"[📍 Open in Google Maps]({maps_link})")

                                # Send email
                                email = match['details'].get('email')
                                if not email:
                                    st.warning("⚠️ No email address found for this person.")
                                else:
                                    with st.spinner("Sending email alert..."):
                                        email_success, email_message = system.send_email_alert(
                                            email, match['name'], location_info
                                        )
                                        if email_success:
                                            st.success("📧 Email alert sent to family!")
                                        else:
                                            st.warning(f"Email alert failed: {email_message}")

                        else:
                            st.info(f"ℹ️ {message}")
                            
                    except Exception as e:
                        st.error(f"Error processing camera image: {str(e)}")
            
            # File upload option
            st.subheader("Or Upload an Image")
            uploaded_search_file = st.file_uploader(
                "Upload an image to search",
                type=['jpg', 'jpeg', 'png'],
                key="search_upload"
            )
            
            if uploaded_search_file is not None:
                with st.spinner("Searching..."):
                    try:
                        # Find person using the uploaded image directly
                        match, message = system.find_person(uploaded_search_file)
                        
                        if match is not None:
                            st.success(f"🎉 **PERSON FOUND!**")
                            
                            # Display match information
                            col_info1, col_info2 = st.columns(2)
                            
                            with col_info1:
                                st.write(f"**Name:** {match['name']}")
                                st.write(f"**Missing Since:** {match['details']['missing_date']}")
                                st.write(f"**Match Confidence:** {match['confidence']:.1f}%")
                                st.write(f"**Detection Model:** {system.face_detection_model.upper()}")
                                
                                # Load and display stored image
                                try:
                                    stored_image = Image.open(match['details']['image_path'])
                                    st.image(stored_image, caption="Stored Photo", width=200)
                                except Exception:
                                    st.write("Stored image not available")
                            
                            with col_info2:
                                # Get location and send email
                                lat, lon, city = system.get_location_from_ip()
                                
                                st.write(f"**Current Location:** {city}")
                                st.write(f"**Coordinates:** {lat}, {lon}")
                                
                                # Display map
                                map_data = [{'lat': lat, 'lon': lon}]
                                st.map(map_data)
                                
                                # Google Maps link
                                maps_link = f"https://www.google.com/maps?q={lat},{lon}"
                                st.markdown(f"[📍 Open in Google Maps]({maps_link})")
                                
                                # Send email alert
                                with st.spinner("Sending email alert..."):
                                    email_success, email_message = system.send_email_alert(
                                        match['details']['email'],
                                        match['name'],
                                        (lat, lon, city)
                                    )
                                    
                                    if email_success:
                                        st.success("📧 Email alert sent to family!")
                                    else:
                                        st.warning(f"Email alert failed: {email_message}")
                        else:
                            st.info(f"ℹ️ {message}")
                            
                    except Exception as e:
                        st.error(f"Error processing uploaded image: {str(e)}")
        
        with col2:
            st.subheader("System Status")
            
            # Display statistics
            total_missing = len(system.details)
            st.metric("Total Missing Persons", total_missing)
            
            if total_missing > 0:
                st.subheader("Registered Missing Persons")
                for name, details in system.details.items():
                    with st.expander(f"👤 {name}"):
                        st.write(f"**Missing Since:** {details['missing_date']}")
                        st.write(f"**Contact:** {details['email']}")
                        st.write(f"**Added:** {details['added_date'][:10]}")

    with tab3:
        st.header("System Settings")
        
        st.subheader("Face Detection Model")
        
        current_model = system.face_detection_model
        
        model_option = st.selectbox(
            "Choose Face Detection Model:",
            options=["hog", "cnn"],
            index=0 if current_model == "hog" else 1,
            help="""
            - **HOG (Histogram of Oriented Gradients)**: Faster processing, works well in good lighting
            - **CNN (Convolutional Neural Network)**: More accurate, better in challenging conditions, but slower
            """
        )
        
        if model_option != current_model:
            system.face_detection_model = model_option
            st.success(f"Face detection model changed to: **{model_option.upper()}**")
            st.info("This change will apply to all new face detections.")
        
        # Display current settings
        st.subheader("Current Configuration")
        col_set1, col_set2 = st.columns(2)
        
        with col_set1:
            st.metric("Detection Model", system.face_detection_model.upper())
            st.metric("Match Tolerance", "0.6")
            
        with col_set2:
            st.metric("Max Image Size", "1600px")
            st.metric("Min Image Size", "200px")
        
        # Performance info
        st.subheader("Performance Information")
        
        if system.face_detection_model == "hog":
            st.info("""
            **HOG Model** - Currently Active
            - ⚡ Fast processing speed
            - 💡 Works well with good lighting and front-facing photos
            - 📱 Suitable for real-time camera input
            - 🎯 Good accuracy for clear, well-lit faces
            """)
        else:
            st.warning("""
            **CNN Model** - Currently Active
            - 🐢 Slower processing speed
            - 🌙 Better performance in low light and challenging conditions
            - 🎯 Higher accuracy overall
            - 💻 Requires more computational resources
            """)
        
        # System statistics
        st.subheader("System Statistics")
        total_persons = len(system.details)
        total_encodings = len(system.encodings)
        
        if total_persons > 0:
            st.write(f"📊 **Database Status:**")
            st.write(f"- Total registered persons: {total_persons}")
            st.write(f"- Face encodings stored: {total_encodings}")
            st.write(f"- Data consistency: {'✅ Good' if total_persons == total_encodings else '⚠️ Issues detected'}")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        Missing Person Recognition System | Built with Streamlit & face_recognition
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()